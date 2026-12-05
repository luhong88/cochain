from typing import Literal

from jaxtyping import Float

from cochain.boundary import BoundaryRestrictionCache
from cochain.complex import SimplicialMesh
from cochain.hodge.laplacians import codifferential
from cochain.metric.tri import tri_hodge_stars
from cochain.sparse.decoupled_tensor import SparseDecoupledTensor


def codifferential_1(
    tri_mesh: SimplicialMesh,
    dual_complex: Literal["circumcentric", "barycentric"] = "barycentric",
    bc_cache: BoundaryRestrictionCache | None = None,
) -> Float[SparseDecoupledTensor, "vert edge"]:
    """Codifferential on discrete 1-forms for a tri mesh."""
    if bc_cache is None:
        return codifferential(
            cbd_km1=tri_mesh.cbd[0],
            mass_k=tri_hodge_stars.star_1(tri_mesh, dual_complex),
            inv_mass_km1=tri_hodge_stars.star_0(tri_mesh).inv,
        )
    else:
        return codifferential(
            cbd_km1=bc_cache.restricted_cbd[0],
            mass_k=bc_cache.restrict_op(
                1, tri_hodge_stars.star_1(tri_mesh, dual_complex)
            ),
            inv_mass_km1=bc_cache.restrict_op(0, tri_hodge_stars.star_0(tri_mesh).inv),
        )


def codifferential_2(
    tri_mesh: SimplicialMesh,
    dual_complex: Literal["circumcentric", "barycentric"] = "barycentric",
    bc_cache: BoundaryRestrictionCache | None = None,
) -> Float[SparseDecoupledTensor, "edge tri"]:
    """Codifferential on discrete 2-forms for a tri mesh."""
    if bc_cache is None:
        return codifferential(
            cbd_km1=tri_mesh.cbd[1],
            mass_k=tri_hodge_stars.star_2(tri_mesh),
            inv_mass_km1=tri_hodge_stars.star_1(tri_mesh, dual_complex).inv,
        )
    else:
        return codifferential(
            cbd_km1=bc_cache.restricted_cbd[1],
            mass_k=bc_cache.restrict_op(2, tri_hodge_stars.star_2(tri_mesh)),
            inv_mass_km1=bc_cache.restrict_op(
                1, tri_hodge_stars.star_1(tri_mesh, dual_complex).inv
            ),
        )


def hodge_laplacian_0(
    tri_mesh: SimplicialMesh,
    dual_complex: Literal["circumcentric", "barycentric"] = "barycentric",
    bc_cache: BoundaryRestrictionCache | None = None,
) -> Float[SparseDecoupledTensor, "vert vert"]:
    """Classical Hodge 0-Laplacian for a tri mesh."""
    if bc_cache is None:
        return codifferential_1(tri_mesh, dual_complex) @ tri_mesh.cbd[0]
    else:
        return (
            codifferential_1(tri_mesh, dual_complex, bc_cache)
            @ bc_cache.restricted_cbd[0]
        )


def hodge_laplacian_1_grad_div(
    tri_mesh: SimplicialMesh,
    dual_complex: Literal["circumcentric", "barycentric"] = "barycentric",
    bc_cache: BoundaryRestrictionCache | None = None,
) -> Float[SparseDecoupledTensor, "edge edge"]:
    """Grad-div component of the classical 1-Laplacian for a tri mesh."""
    if bc_cache is None:
        return tri_mesh.cbd[0] @ codifferential_1(tri_mesh, dual_complex)
    else:
        return bc_cache.restricted_cbd[0] @ codifferential_1(
            tri_mesh, dual_complex, bc_cache
        )


def hodge_laplacian_1_curl_curl(
    tri_mesh: SimplicialMesh,
    dual_complex: Literal["circumcentric", "barycentric"] = "barycentric",
    bc_cache: BoundaryRestrictionCache | None = None,
) -> Float[SparseDecoupledTensor, "edge edge"]:
    """Curl-curl component of the classical 1-Laplacian for a tri mesh."""
    if bc_cache is None:
        return codifferential_2(tri_mesh, dual_complex) @ tri_mesh.cbd[1]
    else:
        return (
            codifferential_2(tri_mesh, dual_complex, bc_cache)
            @ bc_cache.restricted_cbd[1]
        )


def hodge_laplacian_1(
    tri_mesh: SimplicialMesh,
    dual_complex: Literal["circumcentric", "barycentric"] = "barycentric",
    bc_cache: BoundaryRestrictionCache | None = None,
) -> Float[SparseDecoupledTensor, "edge edge"]:
    """Classical Hodge 1-Laplacian for a tri mesh."""
    return SparseDecoupledTensor.assemble(
        hodge_laplacian_1_grad_div(tri_mesh, dual_complex, bc_cache),
        hodge_laplacian_1_curl_curl(tri_mesh, dual_complex, bc_cache),
    )


def hodge_laplacian_2(
    tri_mesh: SimplicialMesh,
    dual_complex: Literal["circumcentric", "barycentric"] = "barycentric",
    bc_cache: BoundaryRestrictionCache | None = None,
) -> Float[SparseDecoupledTensor, "tri tri"]:
    """Classical Hodge 2-Laplacian for a tri mesh."""
    if bc_cache is None:
        return tri_mesh.cbd[1] @ codifferential_2(tri_mesh, dual_complex)
    else:
        return bc_cache.restricted_cbd[1] @ codifferential_2(
            tri_mesh, dual_complex, bc_cache
        )
