from typing import Any, Literal

from jaxtyping import Float
from torch import Tensor

from cochain.boundary import BoundaryRestrictionCache
from cochain.complex import SimplicialMesh
from cochain.hodge.laplacians import (
    MixedWeakLaplacianBlocks,
    weak_down_laplacian,
    weak_up_laplacian,
)
from cochain.metric.tet import tet_hodge_stars, tet_masses
from cochain.metric.tet.tet_stiffness import stiffness_matrix
from cochain.sparse.decoupled_tensor import SparseDecoupledTensor
from cochain.sparse.linalg.solvers import SuperLU


def weak_laplacian_0(
    tet_mesh: SimplicialMesh,
    method: Literal["cotan", "consistent"] = "cotan",
    bc_cache: BoundaryRestrictionCache | None = None,
    *,
    down_scale: float = 1.0,
    up_scale: float = 1.0,
) -> Float[SparseDecoupledTensor, "vert vert"]:
    """Weak 0-Laplacian / stiffness matrix for a tet mesh."""
    match method:
        case "cotan":
            if bc_cache is None:
                return up_scale * stiffness_matrix(tet_mesh)
            else:
                return up_scale * bc_cache.restrict_op(0, stiffness_matrix(tet_mesh))
        case "consistent":
            if bc_cache is None:
                return up_scale * weak_up_laplacian(
                    tet_mesh.cbd[0], tet_masses.mass_1(tet_mesh)
                )
            else:
                return up_scale * weak_up_laplacian(
                    bc_cache.restricted_cbd[0],
                    bc_cache.restrict_op(1, tet_masses.mass_1(tet_mesh)),
                )
        case _:
            raise ValueError(f"Unknown method '{method}'.")


def weak_laplacian_1_grad_div(
    tet_mesh: SimplicialMesh,
    bc_cache: BoundaryRestrictionCache | None = None,
) -> Float[SparseDecoupledTensor | Tensor, "edge edge"]:
    """Grad-div component of the weak 1-Laplacian for a tet mesh."""
    if bc_cache is None:
        return weak_down_laplacian(
            cbd_km1=tet_mesh.cbd[0],
            mass_k=tet_masses.mass_1(tet_mesh),
            inv_mass_km1=tet_hodge_stars.star_0(tet_mesh).inv,
        )
    else:
        return weak_down_laplacian(
            cbd_km1=bc_cache.restricted_cbd[0],
            mass_k=bc_cache.restrict_op(1, tet_masses.mass_1(tet_mesh)),
            inv_mass_km1=bc_cache.restrict_op(0, tet_hodge_stars.star_0(tet_mesh).inv),
        )


def weak_laplacian_1_curl_curl(
    tet_mesh: SimplicialMesh,
    bc_cache: BoundaryRestrictionCache | None = None,
) -> Float[SparseDecoupledTensor, "edge edge"]:
    """Curl-curl component of the weak 1-Laplacian for a tet mesh."""
    if bc_cache is None:
        return weak_up_laplacian(tet_mesh.cbd[1], tet_masses.mass_2(tet_mesh))
    else:
        return weak_up_laplacian(
            bc_cache.restricted_cbd[1],
            bc_cache.restrict_op(2, tet_masses.mass_2(tet_mesh)),
        )


def weak_laplacian_1(
    tet_mesh: SimplicialMesh,
    bc_cache: BoundaryRestrictionCache | None = None,
    *,
    down_scale: float = 1.0,
    up_scale: float = 1.0,
) -> Float[SparseDecoupledTensor | Tensor, "edge edge"]:
    """Weak hybrid 1-Laplacian for a tet mesh."""
    return SparseDecoupledTensor.assemble(
        down_scale * weak_laplacian_1_grad_div(tet_mesh, bc_cache),
        up_scale * weak_laplacian_1_curl_curl(tet_mesh, bc_cache),
    )


def weak_laplacian_2_curl_curl(
    tet_mesh: SimplicialMesh,
    method: Literal["dense", "inv_star", "solver", "mixed"] = "dense",
    bc_cache: BoundaryRestrictionCache | None = None,
    *,
    solver_kwargs: dict[str, Any] | None = None,
    down_scale: float = 1.0,
    up_scale: float = 1.0,
) -> (
    Float[Tensor, "tri tri"]
    | Float[SparseDecoupledTensor, "tri tri"]
    | MixedWeakLaplacianBlocks
):
    """Curl-curl component of the weak 2-Laplacian for a tet mesh."""
    if bc_cache is None:
        d1 = tet_mesh.cbd[1]
        m1 = tet_masses.mass_1(tet_mesh)
        m2 = tet_masses.mass_2(tet_mesh)
    else:
        d1 = bc_cache.restricted_cbd[1]
        m1 = bc_cache.restrict_op(1, tet_masses.mass_1(tet_mesh))
        m2 = bc_cache.restrict_op(2, tet_masses.mass_2(tet_mesh))

    match method:
        case "dense":
            return down_scale * weak_down_laplacian(d1, m2, mass_km1=m1)
        case "inv_star":
            if bc_cache is None:
                s1_inv = tet_hodge_stars.star_1(tet_mesh).inv
            else:
                s1_inv = bc_cache.restrict_op(1, tet_hodge_stars.star_1(tet_mesh).inv)
            return down_scale * weak_down_laplacian(d1, m2, inv_mass_km1=s1_inv)
        case "solver":
            return down_scale * weak_down_laplacian(
                d1,
                m2,
                mass_km1=SuperLU(m1, backend="scipy"),
                solver_kwargs=solver_kwargs,
            )
        case "mixed":
            return MixedWeakLaplacianBlocks(
                cbd_km1=d1,
                cbd_k=None,
                mass_km1=m1,
                mass_k=m2,
                mass_kp1=None,
                down_scale=down_scale,
            )
        case _:
            raise ValueError(f"Unknown method '{method}'.")


def weak_laplacian_2_grad_div(
    tet_mesh: SimplicialMesh,
    bc_cache: BoundaryRestrictionCache | None = None,
) -> Float[SparseDecoupledTensor, "tri tri"]:
    """Grad-div component of the weak 2-Laplacian for a tet mesh."""
    if bc_cache is None:
        return weak_up_laplacian(tet_mesh.cbd[2], tet_masses.mass_3(tet_mesh))
    else:
        return weak_up_laplacian(
            bc_cache.restricted_cbd[2],
            bc_cache.restrict_op(3, tet_masses.mass_3(tet_mesh)),
        )


def weak_laplacian_2(
    tet_mesh: SimplicialMesh,
    method: Literal["dense", "inv_star", "solver", "mixed"] = "dense",
    bc_cache: BoundaryRestrictionCache | None = None,
    *,
    solver_kwargs: dict[str, Any] | None = None,
    down_scale: float = 1.0,
    up_scale: float = 1.0,
) -> (
    Float[Tensor, "tri tri"]
    | Float[SparseDecoupledTensor, "tri tri"]
    | MixedWeakLaplacianBlocks
):
    """Weak 2-Laplacian for a tet mesh."""
    match method:
        case "dense":
            curl_curl = weak_laplacian_2_curl_curl(tet_mesh, "dense", bc_cache)
            grad_div = weak_laplacian_2_grad_div(tet_mesh, bc_cache).to_dense()
            return down_scale * curl_curl + up_scale * grad_div

        case "inv_star":
            curl_curl = weak_laplacian_2_curl_curl(tet_mesh, "inv_star", bc_cache)
            grad_div = weak_laplacian_2_grad_div(tet_mesh, bc_cache)
            return SparseDecoupledTensor.assemble(
                up_scale * grad_div, down_scale * curl_curl
            )

        case "solver":
            curl_curl = weak_laplacian_2_curl_curl(
                tet_mesh, "solver", bc_cache, solver_kwargs=solver_kwargs
            )
            grad_div = weak_laplacian_2_grad_div(tet_mesh, bc_cache).to_dense()
            return down_scale * curl_curl + up_scale * grad_div

        case "mixed":
            if bc_cache is None:
                return MixedWeakLaplacianBlocks(
                    cbd_km1=tet_mesh.cbd[1],
                    cbd_k=tet_mesh.cbd[2],
                    mass_km1=tet_masses.mass_1(tet_mesh),
                    mass_k=tet_masses.mass_2(tet_mesh),
                    mass_kp1=tet_masses.mass_3(tet_mesh),
                    down_scale=down_scale,
                    up_scale=up_scale,
                )
            else:
                return MixedWeakLaplacianBlocks(
                    cbd_km1=bc_cache.restricted_cbd[1],
                    cbd_k=bc_cache.restricted_cbd[2],
                    mass_km1=bc_cache.restrict_op(1, tet_masses.mass_1(tet_mesh)),
                    mass_k=bc_cache.restrict_op(2, tet_masses.mass_2(tet_mesh)),
                    mass_kp1=bc_cache.restrict_op(3, tet_masses.mass_3(tet_mesh)),
                    down_scale=down_scale,
                    up_scale=up_scale,
                )

        case _:
            raise ValueError(f"Unknown method '{method}'.")


def weak_laplacian_3(
    tet_mesh: SimplicialMesh,
    method: Literal["dense", "inv_star", "solver", "mixed"] = "dense",
    bc_cache: BoundaryRestrictionCache | None = None,
    *,
    solver_kwargs: dict[str, Any] | None = None,
    down_scale: float = 1.0,
    up_scale: float = 1.0,
) -> (
    Float[Tensor, "tet tet"]
    | Float[SparseDecoupledTensor, "tet tet"]
    | MixedWeakLaplacianBlocks
):
    """Weak 3-Laplacian for a tet mesh."""
    if bc_cache is None:
        d2 = tet_mesh.cbd[2]
        m2 = tet_masses.mass_2(tet_mesh)
        m3 = tet_masses.mass_3(tet_mesh)
    else:
        d2 = bc_cache.restricted_cbd[2]
        m2 = bc_cache.restrict_op(2, tet_masses.mass_2(tet_mesh))
        m3 = bc_cache.restrict_op(3, tet_masses.mass_3(tet_mesh))

    match method:
        case "dense":
            return down_scale * weak_down_laplacian(d2, m3, mass_km1=m2)

        case "inv_star":
            if bc_cache is None:
                inv_m2 = tet_hodge_stars.star_2(tet_mesh).inv
            else:
                inv_m2 = bc_cache.restrict_op(2, tet_hodge_stars.star_2(tet_mesh).inv)
            return down_scale * weak_down_laplacian(d2, m3, inv_mass_km1=inv_m2)

        case "solver":
            return down_scale * weak_down_laplacian(
                d2,
                m3,
                mass_km1=SuperLU(m2, backend="scipy"),
                solver_kwargs=solver_kwargs,
            )

        case "mixed":
            return MixedWeakLaplacianBlocks(
                cbd_km1=d2,
                cbd_k=None,
                mass_km1=m2,
                mass_k=m3,
                mass_kp1=None,
                down_scale=down_scale,
            )

        case _:
            raise ValueError(f"Unknown method '{method}'.")
