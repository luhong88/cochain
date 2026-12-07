from __future__ import annotations

from dataclasses import dataclass, field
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


@dataclass(frozen=True, eq=False)
class HodgeOperators:
    """
    Dimension-agnostic, degree-indexed test helper for building Hodge operators.

    An instance acts as a lightweight snapshot bound to a mesh's current vertex
    coordinates, metric family, and optional boundary restriction cache. Mass
    matrices and Hodge stars are computed lazily and cached per degree. Use
    `restrict(bc_cache)` to derive a restricted view that shares the underlying
    unrestricted metric tensors (useful for affine systems and `gradcheck`).

    Metric vs. method interactions
    ------------------------------
    - `metric="consistent"` uses Whitney mass matrices (`mass_k`) as $M_k$:
      - `method="dense" | "solver" | "mixed"` invert $M_{k-1}$ consistently
        (exact Schur complement or mixed saddle-point blocks).
      - `method="inv_star"` approximates $M_{k-1}^{-1}$ with the diagonal
        barycentric Hodge star (`star_{k-1}.inv`), yielding a sparse hybrid
        operator.
    - `metric="barycentric" | "circumcentric"` uses diagonal Hodge stars
      (`star_k`) as $M_k$ (`"circumcentric"` is 2D tri meshes only):
      - `method="inv_star"` is exact and sparse.
      - `method="dense" | "solver"` are exact and dense.
      - `method="mixed"` is invalid (raises `ValueError`, since $M_{k-1}$ is
        diagonal).
    - Degree-specific rules for `weak_laplacian(k, method)`:
      - At `k = 0`, there is no down component: `"cotan"` returns the cotan
        stiffness matrix; `"up"` (as well as `"inv_star"`, `"dense"`, and
        `"solver"`, for convenience in degree loops) returns the sparse
        `weak_up_laplacian(0)`; `"mixed"` raises `ValueError`.
      - At `k > 0`, `"cotan"` and `"up"` raise `ValueError`.
    """

    mesh: SimplicialMesh
    metric: Literal["consistent", "barycentric", "circumcentric"] = "consistent"
    bc_cache: BoundaryRestrictionCache | None = None
    _base: HodgeOperators | None = field(default=None, repr=False, kw_only=True)
    _masses: dict[int, BaseDecoupledTensor] = field(
        default_factory=dict, init=False, repr=False
    )
    _stars: dict[int, DiagDecoupledTensor] = field(
        default_factory=dict, init=False, repr=False
    )
    _stiffness: SparseDecoupledTensor | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self):
        if self.mesh.dim not in (2, 3):
            raise ValueError(f"Unsupported mesh dimension: {self.mesh.dim}.")
        if self.metric not in ("consistent", "barycentric", "circumcentric"):
            raise ValueError(f"Unknown metric '{self.metric}'.")
        if self.mesh.dim == 3 and self.metric == "circumcentric":
            raise ValueError(
                "Circumcentric Hodge stars are only available for 2D tri meshes."
            )

    @property
    def dim(self) -> int:
        return self.mesh.dim

    @property
    def _is_star_metric(self) -> bool:
        return self.metric in ("barycentric", "circumcentric")

    @property
    def _dual_complex(self) -> Literal["barycentric", "circumcentric"]:
        return "circumcentric" if self.metric == "circumcentric" else "barycentric"

    def _validate_deg(self, k: int, *, min_k: int = 0, max_k: int | None = None):
        upper = self.dim if max_k is None else max_k
        if not (min_k <= k <= upper):
            raise ValueError(
                f"Degree k={k} out of valid range [{min_k}, {upper}] for "
                f"{self.dim}D mesh."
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
            object.__setattr__(self, "_stiffness", op)
        return op

    def codifferential(
        self,
        k: int,
        codiff_method: Literal["dense", "inv_star", "solver"],
        *,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[SparseDecoupledTensor | Tensor, "km1_splx k_splx"]:
        """Return the discrete k-codifferential using the specified inversion `method`."""
        self._validate_deg(k, min_k=1)

        d_km1 = self.cbd(k - 1)
        m_k = self.mass(k)

        match codiff_method:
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
                raise ValueError(f"Unknown codifferential method '{codiff_method}'.")

    def weak_down_laplacian(
        self,
        k: int,
        down_method: Literal["dense", "inv_star", "solver", "mixed"],
        *,
        down_scale: float = 1.0,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[
        Tensor | SparseDecoupledTensor | MixedWeakLaplacianBlocks, "k_splx k_splx"
    ]:
        """Return the down component of the weak k-Laplacian."""
        self._validate_deg(k, min_k=1)

        d_km1 = self.cbd(k - 1)
        m_k = self.mass(k)

        match down_method:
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
                raise ValueError(f"Unknown down Laplacian method '{down_method}'.")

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
        laplacian_method: Literal[
            "dense", "inv_star", "solver", "mixed", "up", "cotan"
        ],
        *,
        down_scale: float = 1.0,
        up_scale: float = 1.0,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[
        Tensor | SparseDecoupledTensor | MixedWeakLaplacianBlocks, "k_splx k_splx"
    ]:
        """Return the full weak k-Laplacian (or `MixedWeakLaplacianBlocks`)."""
        self._validate_deg(k)

        if k == 0:
            match laplacian_method:
                case "cotan":
                    return self.weak_up_laplacian(0, up_scale=up_scale, cotan=True)
                case "up" | "dense" | "inv_star" | "solver":
                    return self.weak_up_laplacian(0, up_scale=up_scale)
                case "mixed":
                    raise ValueError("Mixed formulation is only defined for k >= 1.")
                case _:
                    raise ValueError(f"Unknown Laplacian method '{laplacian_method}'.")

        if laplacian_method == "cotan":
            raise ValueError("Cotan stiffness is only defined for k = 0.")
        if laplacian_method == "up":
            raise ValueError(
                "Method 'up' is only valid for k = 0; call weak_up_laplacian() "
                "for the up component alone."
            )

        if k == self.dim:
            return self.weak_down_laplacian(
                k,
                down_method=laplacian_method,
                down_scale=down_scale,
                solver_kwargs=solver_kwargs,
            )

        match laplacian_method:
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
                raise ValueError(f"Unknown Laplacian method '{laplacian_method}'.")

    def hodge_down_laplacian(
        self,
        k: int,
        codiff_method: Literal["dense", "inv_star", "solver"],
        *,
        down_scale: float = 1.0,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[SparseDecoupledTensor | Tensor, "k_splx k_splx"]:
        """Return the down component of the classical (strong) Hodge k-Laplacian."""
        self._validate_deg(k, min_k=1)
        return down_scale * (
            self.cbd(k - 1)
            @ self.codifferential(
                k, codiff_method=codiff_method, solver_kwargs=solver_kwargs
            )
        )

    def hodge_up_laplacian(
        self,
        k: int,
        codiff_method: Literal["dense", "inv_star", "solver"],
        *,
        up_scale: float = 1.0,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[SparseDecoupledTensor | Tensor, "k_splx k_splx"]:
        """Return the up component of the classical (strong) Hodge k-Laplacian."""
        self._validate_deg(k, max_k=self.dim - 1)
        return up_scale * (
            self.codifferential(
                k + 1, codiff_method=codiff_method, solver_kwargs=solver_kwargs
            )
            @ self.cbd(k)
        )

    def hodge_laplacian(
        self,
        k: int,
        codiff_method: Literal["dense", "inv_star", "solver"],
        *,
        down_scale: float = 1.0,
        up_scale: float = 1.0,
        solver_kwargs: dict[str, Any] | None = None,
    ) -> Float[SparseDecoupledTensor | Tensor, "k_splx k_splx"]:
        """Return the classical (strong) Hodge k-Laplacian."""
        self._validate_deg(k)
        if k == 0:
            return self.hodge_up_laplacian(
                0,
                codiff_method=codiff_method,
                up_scale=up_scale,
                solver_kwargs=solver_kwargs,
            )
        if k == self.dim:
            return self.hodge_down_laplacian(
                k,
                codiff_method=codiff_method,
                down_scale=down_scale,
                solver_kwargs=solver_kwargs,
            )

        down = self.hodge_down_laplacian(
            k,
            codiff_method=codiff_method,
            down_scale=down_scale,
            solver_kwargs=solver_kwargs,
        )
        up = self.hodge_up_laplacian(
            k,
            codiff_method=codiff_method,
            up_scale=up_scale,
            solver_kwargs=solver_kwargs,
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
        harmonic_method: Literal["dense", "inv_star", "solver", "up", "cotan"]
        | None = None,
        down_scale: float = 1.0,
        up_scale: float = 1.0,
        verify: bool = True,
    ) -> Float[Tensor, "k_splx betti"]:
        """
        Compute a detached M_k-orthonormal harmonic basis of dimension `betti`.

        When `betti == 0`, returns an empty `(n_k, 0)` tensor without running a
        GEP (neither `op` nor `method` is required). When `betti > 0`, exactly
        one of `op` (an already-assembled matrix weak k-Laplacian) or `method`
        (passed to `weak_laplacian()`) must be provided.
        """
        self._validate_deg(k)
        if betti < 0:
            raise ValueError(f"'betti' must be nonnegative; got {betti}.")
        if betti == 0:
            return torch.empty(
                (self.n_splx(k), 0), dtype=self.mesh.dtype, device=self.mesh.device
            )

        if (op is None) == (harmonic_method is None):
            raise ValueError(
                "When betti > 0, exactly one of 'op' and 'harmonic_method' must be provided."
            )

        with torch.no_grad():
            if op is None:
                op = self.weak_laplacian(
                    k,
                    laplacian_method=harmonic_method,
                    down_scale=down_scale,
                    up_scale=up_scale,
                )
            if isinstance(op, MixedWeakLaplacianBlocks):
                raise TypeError(
                    "'op' must be a matrix operator; pass 'method' instead to "
                    "assemble the Schur-complement weak Laplacian."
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
