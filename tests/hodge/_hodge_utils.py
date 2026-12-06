from __future__ import annotations

try:
    from typing import TypeAlias
except ImportError:
    from typing_extensions import TypeAlias

from typing import Any, Literal

import torch
from jaxtyping import Float
from torch import Tensor

from cochain.boundary import BoundaryRestrictionCache
from cochain.complex import SimplicialMesh
from cochain.hodge.kernel import check_harmonic_basis
from cochain.hodge.laplacians import (
    MixedWeakLaplacianBlocks,
    codifferential,
    weak_down_laplacian,
    weak_up_laplacian,
)
from cochain.metric.tet import tet_hodge_stars, tet_masses, tet_stiffness
from cochain.metric.tri import tri_hodge_stars, tri_masses, tri_stiffness
from cochain.sparse.decoupled_tensor import (
    BaseDecoupledTensor,
    DiagDecoupledTensor,
    SparseDecoupledTensor,
)
from cochain.sparse.linalg.eigen import solve_dense_gep
from cochain.sparse.linalg.solvers import SuperLU

Metric: TypeAlias = Literal["consistent", "barycentric", "circumcentric"]
CodiffMethod: TypeAlias = Literal["dense", "inv_star", "solver"]
DownMethod: TypeAlias = Literal["dense", "inv_star", "solver", "mixed"]
LaplacianMethod: TypeAlias = Literal["dense", "inv_star", "solver", "mixed", "cotan"]

_TRI_MASSES = (
    tri_masses.mass_0,
    tri_masses.mass_1,
    tri_masses.mass_2,
)
_TET_MASSES = (
    tet_masses.mass_0,
    tet_masses.mass_1,
    tet_masses.mass_2,
    tet_masses.mass_3,
)
_TET_STARS = (
    tet_hodge_stars.star_0,
    tet_hodge_stars.star_1,
    tet_hodge_stars.star_2,
    tet_hodge_stars.star_3,
)


class HodgeOperators:
    """
    Dimension-agnostic, degree-indexed test helper for building Hodge operators.

    An instance acts as a lightweight snapshot bound to a mesh's current vertex
    coordinates, metric family, and optional boundary restriction cache. Mass
    matrices and Hodge stars are computed lazily and cached per degree. Use
    `restrict(bc_cache)` to derive a restricted view that shares the underlying
    unrestricted metric tensors (useful for affine systems and `gradcheck`).
    """

    def __init__(
        self,
        mesh: SimplicialMesh,
        metric: Metric = "consistent",
        bc_cache: BoundaryRestrictionCache | None = None,
        *,
        _base: HodgeOperators | None = None,
    ):
        if mesh.dim not in (2, 3):
            raise ValueError(f"Unsupported mesh dimension: {mesh.dim}.")
        if metric not in ("consistent", "barycentric", "circumcentric"):
            raise ValueError(f"Unknown metric '{metric}'.")
        if mesh.dim == 3 and metric == "circumcentric":
            raise ValueError(
                "Circumcentric Hodge stars are only available for 2D tri meshes."
            )

        self.mesh = mesh
        self.metric: Metric = metric
        self.bc_cache = bc_cache
        self._base = _base

        self._masses: dict[int, BaseDecoupledTensor] = {}
        self._stars: dict[int, DiagDecoupledTensor] = {}
        self._stiffness: SparseDecoupledTensor | None = None

    @property
    def dim(self) -> int:
        return self.mesh.dim

    @property
    def _is_star_metric(self) -> bool:
        return self.metric in ("barycentric", "circumcentric")

    @property
    def _dual_complex(self) -> Literal["barycentric", "circumcentric"]:
        return "circumcentric" if self.metric == "circumcentric" else "barycentric"

    @property
    def _default_down_method(self) -> Literal["inv_star", "dense"]:
        return "inv_star" if self._is_star_metric else "dense"

    def _validate_deg(self, k: int, *, min_k: int = 0, max_k: int | None = None):
        upper = self.dim if max_k is None else max_k
        if not (min_k <= k <= upper):
            raise ValueError(
                f"Degree k={k} out of valid range [{min_k}, {upper}] for {self.dim}D mesh."
            )

    def restrict(self, bc_cache: BoundaryRestrictionCache) -> HodgeOperators:
        """Return a boundary-restricted view sharing this instance's full operators."""
        if self.bc_cache is not None:
            raise ValueError("Cannot restrict an already-restricted HodgeOperators.")
        return HodgeOperators(
            self.mesh,
            metric=self.metric,
            bc_cache=bc_cache,
            _base=self,
        )

    def n_splx(self, k: int) -> int:
        self._validate_deg(k)
        if self.bc_cache is None:
            return self.mesh.n_splx[k]
        return self.bc_cache.bc_sel.n_retained_splx[k]

    def cbd(self, k: int) -> Float[SparseDecoupledTensor, "kp1_splx k_splx"]:
        self._validate_deg(k, max_k=self.dim - 1)
        if self.bc_cache is None:
            return self.mesh.cbd[k]
        return self.bc_cache.restricted_cbd[k]

    def star(self, k: int) -> Float[DiagDecoupledTensor, "k_splx k_splx"]:
        """Return the diagonal Hodge k-star (restricted if `bc_cache` is set)."""
        self._validate_deg(k)
        if k in self._stars:
            return self._stars[k]

        if self._base is not None:
            op = self.bc_cache.restrict_op(k, self._base.star(k))
        else:
            if self.dim == 2:
                match k:
                    case 0:
                        raw_op = tri_hodge_stars.star_0(self.mesh)
                    case 1:
                        raw_op = tri_hodge_stars.star_1(
                            self.mesh, dual_complex=self._dual_complex
                        )
                    case 2:
                        raw_op = tri_hodge_stars.star_2(self.mesh)
            else:
                raw_op = _TET_STARS[k](self.mesh)

            op = (
                raw_op
                if self.bc_cache is None
                else self.bc_cache.restrict_op(k, raw_op)
            )

        # In this class, computed operatores are written into the caches (_stars,
        # _masses, and _stiffness) only when gradient tracking is enabled. This
        # is because caching a detached tensor breaks the computation graph later
        # if a cache hit is found when gradi tracking is enabled, but reading
        # a grad-tracked tensor under no_grad() is safe.
        if torch.is_grad_enabled():
            self._stars[k] = op

        return op

    def mass(self, k: int) -> Float[BaseDecoupledTensor, "k_splx k_splx"]:
        """Return the active degree-k metric operator (consistent mass or Hodge star)."""
        self._validate_deg(k)
        if self._is_star_metric:
            return self.star(k)

        if k in self._masses:
            return self._masses[k]

        if self._base is not None:
            op = self.bc_cache.restrict_op(k, self._base.mass(k))
        else:
            raw_op = (
                _TRI_MASSES[k](self.mesh)
                if self.dim == 2
                else _TET_MASSES[k](self.mesh)
            )
            op = (
                raw_op
                if self.bc_cache is None
                else self.bc_cache.restrict_op(k, raw_op)
            )

        if torch.is_grad_enabled():
            self._masses[k] = op

        return op

    def stiffness_matrix(self) -> Float[SparseDecoupledTensor, "vert vert"]:
        """Return the cotan degree 0 stiffness matrix."""
        if self._stiffness is not None:
            return self._stiffness

        if self._base is not None:
            op = self.bc_cache.restrict_op(0, self._base.stiffness_matrix())
        else:
            raw_op = (
                tri_stiffness.stiffness_matrix(self.mesh)
                if self.dim == 2
                else tet_stiffness.stiffness_matrix(self.mesh)
            )
            op = (
                raw_op
                if self.bc_cache is None
                else self.bc_cache.restrict_op(0, raw_op)
            )

        if torch.is_grad_enabled():
            self._stiffness = op

        return op

    def codifferential(
        self,
        k: int,
        method: CodiffMethod | None = None,
        *,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[SparseDecoupledTensor | Tensor, "km1_splx k_splx"]:
        """Return the discrete k-codifferential."""
        self._validate_deg(k, min_k=1)
        resolved_method = self._default_down_method if method is None else method

        d_km1 = self.cbd(k - 1)
        m_k = self.mass(k)

        match resolved_method:
            case "dense":
                return codifferential(d_km1, m_k, mass_km1=self.mass(k - 1))
            case "inv_star":
                return codifferential(d_km1, m_k, inv_mass_km1=self.star(k - 1).inv)
            case "solver":
                return codifferential(
                    d_km1,
                    m_k,
                    mass_km1=SuperLU(self.mass(k - 1), backend="scipy"),
                    solver_kwargs=solver_kwargs,
                )
            case _:
                raise ValueError(f"Unknown codifferential method '{resolved_method}'.")

    def weak_down_laplacian(
        self,
        k: int,
        method: DownMethod | None = None,
        *,
        down_scale: float = 1.0,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[
        Tensor | SparseDecoupledTensor | MixedWeakLaplacianBlocks, "k_splx k_splx"
    ]:
        """Return the down component of the weak k-Laplacian."""
        self._validate_deg(k, min_k=1)
        resolved_method = self._default_down_method if method is None else method

        d_km1 = self.cbd(k - 1)
        m_k = self.mass(k)

        match resolved_method:
            case "dense":
                return down_scale * weak_down_laplacian(
                    d_km1, m_k, mass_km1=self.mass(k - 1)
                )
            case "inv_star":
                return down_scale * weak_down_laplacian(
                    d_km1, m_k, inv_mass_km1=self.star(k - 1).inv
                )
            case "solver":
                return down_scale * weak_down_laplacian(
                    d_km1,
                    m_k,
                    mass_km1=SuperLU(self.mass(k - 1), backend="scipy"),
                    solver_kwargs=solver_kwargs,
                )
            case "mixed":
                return MixedWeakLaplacianBlocks(
                    cbd_km1=d_km1,
                    cbd_k=None,
                    mass_km1=self.mass(k - 1),
                    mass_k=m_k,
                    mass_kp1=None,
                    down_scale=down_scale,
                )
            case _:
                raise ValueError(f"Unknown down Laplacian method '{resolved_method}'.")

    def weak_up_laplacian(
        self,
        k: int,
        *,
        up_scale: float = 1.0,
        cotan: bool = False,
    ) -> Float[SparseDecoupledTensor, "k_splx k_splx"]:
        """Return the up component of the weak k-Laplacian."""
        self._validate_deg(k, max_k=self.dim - 1)

        if cotan:
            if k != 0:
                raise ValueError("Cotan stiffness is only defined for k = 0.")
            return up_scale * self.stiffness_matrix()

        return up_scale * weak_up_laplacian(self.cbd(k), self.mass(k + 1))

    def weak_laplacian(
        self,
        k: int,
        method: LaplacianMethod | None = None,
        *,
        down_scale: float = 1.0,
        up_scale: float = 1.0,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[
        Tensor | SparseDecoupledTensor | MixedWeakLaplacianBlocks, "k_splx k_splx"
    ]:
        """Return the full weak k-Laplacian (or MixedWeakLaplacianBlocks)."""
        self._validate_deg(k)

        if k == 0:
            match method:
                case "cotan":
                    return self.weak_up_laplacian(0, up_scale=up_scale, cotan=True)
                case None | "dense" | "inv_star" | "solver":
                    return self.weak_up_laplacian(0, up_scale=up_scale)
                case "mixed":
                    raise ValueError("Mixed formulation is only defined for k >= 1.")
                case _:
                    raise ValueError(f"Unknown Laplacian method '{method}'.")

        if method == "cotan":
            raise ValueError("Cotan stiffness is only defined for k = 0.")

        if k == self.dim:
            return self.weak_down_laplacian(
                k,
                method=method,
                down_scale=down_scale,
                solver_kwargs=solver_kwargs,
            )

        resolved_method = self._default_down_method if method is None else method

        match resolved_method:
            case "dense":
                down = self.weak_down_laplacian(k, "dense", down_scale=down_scale)
                up = self.weak_up_laplacian(k, up_scale=up_scale).to_dense()
                return down + up
            case "inv_star":
                down = self.weak_down_laplacian(k, "inv_star", down_scale=down_scale)
                up = self.weak_up_laplacian(k, up_scale=up_scale)
                return SparseDecoupledTensor.assemble(down, up)
            case "solver":
                down = self.weak_down_laplacian(
                    k,
                    "solver",
                    down_scale=down_scale,
                    solver_kwargs=solver_kwargs,
                )
                up = self.weak_up_laplacian(k, up_scale=up_scale).to_dense()
                return down + up
            case "mixed":
                return MixedWeakLaplacianBlocks(
                    cbd_km1=self.cbd(k - 1),
                    cbd_k=self.cbd(k),
                    mass_km1=self.mass(k - 1),
                    mass_k=self.mass(k),
                    mass_kp1=self.mass(k + 1),
                    down_scale=down_scale,
                    up_scale=up_scale,
                )
            case _:
                raise ValueError(f"Unknown Laplacian method '{resolved_method}'.")

    def hodge_down_laplacian(
        self,
        k: int,
        method: CodiffMethod | None = None,
        *,
        down_scale: float = 1.0,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[SparseDecoupledTensor | Tensor, "k_splx k_splx"]:
        """Return the down component of the classical (strong) Hodge k-Laplacian."""
        self._validate_deg(k, min_k=1)
        return down_scale * (
            self.cbd(k - 1)
            @ self.codifferential(k, method=method, solver_kwargs=solver_kwargs)
        )

    def hodge_up_laplacian(
        self,
        k: int,
        method: CodiffMethod | None = None,
        *,
        up_scale: float = 1.0,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[SparseDecoupledTensor | Tensor, "k_splx k_splx"]:
        """Return the up component of the classical (strong) Hodge k-Laplacian."""
        self._validate_deg(k, max_k=self.dim - 1)
        return up_scale * (
            self.codifferential(k + 1, method=method, solver_kwargs=solver_kwargs)
            @ self.cbd(k)
        )

    def hodge_laplacian(
        self,
        k: int,
        method: CodiffMethod | None = None,
        *,
        down_scale: float = 1.0,
        up_scale: float = 1.0,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[SparseDecoupledTensor | Tensor, "k_splx k_splx"]:
        """Return the classical (strong) Hodge k-Laplacian."""
        self._validate_deg(k)
        if k == 0:
            return self.hodge_up_laplacian(
                0, method=method, up_scale=up_scale, solver_kwargs=solver_kwargs
            )
        if k == self.dim:
            return self.hodge_down_laplacian(
                k, method=method, down_scale=down_scale, solver_kwargs=solver_kwargs
            )

        down = self.hodge_down_laplacian(
            k, method=method, down_scale=down_scale, solver_kwargs=solver_kwargs
        )
        up = self.hodge_up_laplacian(
            k, method=method, up_scale=up_scale, solver_kwargs=solver_kwargs
        )
        if isinstance(down, SparseDecoupledTensor) and isinstance(
            up, SparseDecoupledTensor
        ):
            return SparseDecoupledTensor.assemble(down, up)
        return down.to_dense() + up.to_dense()

    def harmonic_basis(
        self,
        k: int,
        betti: int,
        *,
        op: Float[Tensor | SparseDecoupledTensor, "k_splx k_splx"] | None = None,
        method: Literal["dense", "inv_star", "solver", "cotan"] | None = None,
        down_scale: float = 1.0,
        up_scale: float = 1.0,
        verify: bool = True,
    ) -> Float[Tensor, "k_splx betti"]:
        """
        Compute a detached M_k-orthonormal harmonic basis of dimension `betti`.

        When `betti == 0`, returns an empty `(n_k, 0)` tensor without running a GEP.
        When `op` is omitted, assembles the weak k-Laplacian using `method` (defaulting
        to `"inv_star"` for star metrics and `"dense"` for consistent metrics).
        """
        self._validate_deg(k)
        if betti < 0:
            raise ValueError(f"'betti' must be nonnegative; got {betti}.")
        if betti == 0:
            return torch.empty(
                (self.n_splx(k), 0), dtype=self.mesh.dtype, device=self.mesh.device
            )

        with torch.no_grad():
            if op is None:
                op = self.weak_laplacian(
                    k,
                    method=method,
                    down_scale=down_scale,
                    up_scale=up_scale,
                )
            if isinstance(op, MixedWeakLaplacianBlocks):
                raise TypeError(
                    "'op' must be a matrix operator; omit 'op' to assemble the "
                    "Schur-complement weak Laplacian automatically."
                )

            m_k = self.mass(k)
            eig_vals, eig_vecs = solve_dense_gep(
                op.to_dense().detach(), m_k.to_dense().detach()
            )
            if not verify:
                return eig_vecs[:, :betti]

            return check_harmonic_basis(
                betti=betti,
                eig_vals=eig_vals,
                eig_vecs=eig_vecs,
                cbd_km1=self.cbd(k - 1) if k > 0 else None,
                cbd_k=self.cbd(k) if k < self.dim else None,
                mass_k=m_k,
                on_failure="raise",
            ).basis
