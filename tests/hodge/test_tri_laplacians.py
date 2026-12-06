import pytest
import torch

from cochain.boundary import BoundaryRestrictionCache, BoundarySelection
from cochain.complex import SimplicialMesh
from cochain.metric.tri import tri_hodge_stars

from ._hodge_utils import HodgeOperators


def test_l0_stiffness_relation(two_tris_mesh: SimplicialMesh, device):
    """Check that the 0-Laplacian and the stiffness matrix are related through the 0-star."""
    ops = HodgeOperators(two_tris_mesh.to(device), metric="circumcentric")

    stiffness_direct = ops.stiffness_matrix().to_dense()
    stiffness_indirect = (ops.star(0) @ ops.hodge_laplacian(0, "inv_star")).to_dense()

    torch.testing.assert_close(stiffness_indirect, stiffness_direct)


def test_l0_direct_construction(two_tris_mesh: SimplicialMesh, device):
    """
    Test alternative 0-Laplacian construction routes.

    Constructing 0-Laplacian through the codifferential and coboundary operators
    should give the same matrix as through the stiffness matrix.
    """
    ops = HodgeOperators(two_tris_mesh.to(device), metric="circumcentric")

    l0_via_cotan = ops.hodge_laplacian(0, "inv_star").to_dense()
    l0 = (ops.codifferential(1, "inv_star") @ ops.cbd(0)).to_dense()

    torch.testing.assert_close(l0, l0_via_cotan)


@pytest.mark.parametrize("k, betti", [(0, 1), (1, 0), (2, 0)])
@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_disk_homology_group_dims(
    k, betti, dual_complex, tent_mesh: SimplicialMesh, device
):
    ops = HodgeOperators(tent_mesh.to(device), metric=dual_complex)
    operator = ops.hodge_laplacian(k, "inv_star").to_dense()
    dim_ker = operator.shape[0] - torch.linalg.matrix_rank(operator)
    torch.testing.assert_close(dim_ker, torch.tensor(betti, device=device))


@pytest.mark.parametrize(
    "k, abs_betti, rel_betti, mixed_rel_betti",
    [
        (0, 1, 0, 0),
        (1, 1, 1, 0),
        (2, 0, 1, 0),
    ],
)
@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_annulus_absolute_and_relative_homology_group_dims(
    k,
    abs_betti,
    rel_betti,
    mixed_rel_betti,
    dual_complex,
    flat_annulus_mesh: SimplicialMesh,
    flat_annulus_inner_bc: BoundarySelection,
    flat_annulus_outer_bc: BoundarySelection,
    device,
):
    mesh = flat_annulus_mesh.to(device)
    full_ops = HodgeOperators(mesh, metric=dual_complex)
    abs_operator = full_ops.hodge_laplacian(k, "inv_star").to_dense()

    bc_cases = [
        (BoundarySelection.from_absolute_bc(mesh), abs_betti),
        (BoundarySelection.from_relative_bc(mesh), rel_betti),
        (flat_annulus_inner_bc.to(device), mixed_rel_betti),
        (flat_annulus_outer_bc.to(device), mixed_rel_betti),
    ]

    for idx, (bc_sel, betti) in enumerate(bc_cases):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)
        operator = full_ops.restrict(bc_cache).hodge_laplacian(k, "inv_star").to_dense()
        dim_ker = operator.shape[0] - torch.linalg.matrix_rank(operator)
        torch.testing.assert_close(dim_ker, torch.tensor(betti, device=device))

        # For the absolute BC, also check that the unrestricted original Laplacian
        # is identical to the restricted operator.
        if idx == 0:
            torch.testing.assert_close(operator, abs_operator)


@pytest.mark.parametrize("k, betti", [(0, 1), (1, 0), (2, 1)])
@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_sphere_homology_group_dims(
    k, betti, dual_complex, icosphere_mesh: SimplicialMesh, device
):
    ops = HodgeOperators(icosphere_mesh.to(device), metric=dual_complex)
    operator = ops.hodge_laplacian(k, "inv_star").to_dense()
    dim_ker = operator.shape[0] - torch.linalg.matrix_rank(operator)
    torch.testing.assert_close(dim_ker, torch.tensor(betti, device=device))


@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_laplacian_0_kernel(dual_complex, tent_mesh: SimplicialMesh, device):
    ops = HodgeOperators(tent_mesh.to(device), metric=dual_complex)
    row_sum = ops.hodge_laplacian(0, "inv_star").to_dense().sum(dim=-1)
    torch.testing.assert_close(row_sum, torch.zeros_like(row_sum))


@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_laplacian_2_kernel(dual_complex, hollow_tet_mesh: SimplicialMesh, device):
    """Check that the tri area vector is in the kernel of the 2-Laplacian for a closed mesh."""
    mesh = hollow_tet_mesh.to(device)
    ops = HodgeOperators(mesh, metric=dual_complex)

    l2 = ops.hodge_laplacian(2, "inv_star")
    areas = tri_hodge_stars.compute_tri_areas(mesh.vert_coords, mesh.tris)

    zeros = (l2 @ areas).to_dense()
    torch.testing.assert_close(zeros, torch.zeros_like(zeros))


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_laplacian_symmetry(k, dual_complex, hollow_tet_mesh: SimplicialMesh, device):
    """Test that the stiffness matrices are symmetric, but the corresponding Laplacians are not."""
    ops = HodgeOperators(hollow_tet_mesh.to(device), metric=dual_complex)

    laplacian_i = ops.hodge_laplacian(k, "inv_star")
    stiffness_i = ops.star(k) @ laplacian_i

    torch.testing.assert_close(stiffness_i.to_dense(), stiffness_i.T.to_dense())
    assert not torch.allclose(laplacian_i.to_dense(), laplacian_i.T.to_dense())


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_laplacian_PSD(k, dual_complex, hollow_tet_mesh: SimplicialMesh, device):
    """Test that the stiffness matrices are positive semi-definite."""
    ops = HodgeOperators(hollow_tet_mesh.to(device), metric=dual_complex)

    stiffness_i = (ops.star(k) @ ops.hodge_laplacian(k, "inv_star")).to_dense()
    eigs = torch.linalg.eigvalsh(stiffness_i)
    assert eigs.min() >= -1e-6


@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_laplacian_1_orthogonality(
    dual_complex, hollow_tet_mesh: SimplicialMesh, device
):
    """Test that composing the up and down 1-Laplacian gives zero."""
    ops = HodgeOperators(hollow_tet_mesh.to(device), metric=dual_complex)

    l1_grad_div = ops.hodge_down_laplacian(1, "inv_star")
    l1_curl_curl = ops.hodge_up_laplacian(1, "inv_star")

    composition_1 = (l1_grad_div @ l1_curl_curl).to_dense()
    composition_2 = (l1_curl_curl @ l1_grad_div).to_dense()

    torch.testing.assert_close(composition_1, torch.zeros_like(composition_1))
    torch.testing.assert_close(composition_2, torch.zeros_like(composition_2))


@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_laplacian_1_curl_free(dual_complex, hollow_tet_mesh: SimplicialMesh, device):
    """The curl-curl 1-Laplacian annihilates a curl-free 1-cochain."""
    mesh = hollow_tet_mesh.to(device)
    ops = HodgeOperators(mesh, metric=dual_complex)

    x0 = mesh.vert_coords.sum(axis=-1, keepdim=True)
    # A gradient field is irrotational.
    x1_irrotational = ops.cbd(0) @ x0

    x1_zero = (ops.hodge_up_laplacian(1, "inv_star") @ x1_irrotational).to_dense()
    torch.testing.assert_close(x1_zero, torch.zeros_like(x1_zero))


@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_laplacian_1_div_free(dual_complex, hollow_tet_mesh: SimplicialMesh, device):
    """The grad-div 1-Laplacian annihilates a div-free 1-cochain."""
    mesh = hollow_tet_mesh.to(device)
    ops = HodgeOperators(mesh, metric=dual_complex)

    x2 = torch.randn(mesh.n_tris, dtype=torch.float32, device=mesh.device)

    # The curl of a vector field is divergence-free.
    x1_solenoidal = ops.codifferential(2, "inv_star") @ x2
    x1_zero = (ops.hodge_down_laplacian(1, "inv_star") @ x1_solenoidal).to_dense()
    torch.testing.assert_close(x1_zero, torch.zeros_like(x1_zero))


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_codiff_adjoint_relation(
    k, dual_complex, hollow_tet_mesh: SimplicialMesh, device
):
    """Check that the k-codiff and the (k-1)-cbd are adjoints."""
    mesh = hollow_tet_mesh.to(device)
    ops = HodgeOperators(mesh, metric=dual_complex)

    x_km1 = torch.randn(mesh.n_splx[k - 1], dtype=mesh.dtype, device=mesh.device)
    x_k = torch.randn(mesh.n_splx[k], dtype=mesh.dtype, device=mesh.device)

    dot_1 = torch.dot(ops.cbd(k - 1) @ x_km1, ops.star(k) @ x_k)
    dot_2 = torch.dot(
        x_km1, ops.star(k - 1) @ (ops.codifferential(k, "inv_star") @ x_k)
    )

    torch.testing.assert_close(dot_1, dot_2)


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_laplacian_backward(k, dual_complex, hollow_tet_mesh: SimplicialMesh, device):
    mesh = hollow_tet_mesh.detach().clone().to(device)
    mesh.requires_grad_()

    l = HodgeOperators(mesh, metric=dual_complex).hodge_laplacian(k, "inv_star")
    l.values.sum().backward()

    assert mesh.grad is not None
    assert torch.isfinite(mesh.grad).all()


@pytest.mark.parametrize("k", [0, 1, 2])
@pytest.mark.parametrize("dual_complex", ["circumcentric", "barycentric"])
def test_laplacian_gradcheck(k, dual_complex, hollow_tet_mesh: SimplicialMesh, device):
    # Scale the vertex coordinates by a factor of 100 to improve numerical
    # precision for gradcheck (esp. for the grad-div component of L_1).
    vert_coords = 100.0 * hollow_tet_mesh.vert_coords.clone().to(
        dtype=torch.float64, device=device
    )
    vert_coords.requires_grad_()

    def laplacian_fxn(test_vert_coords):
        mesh = hollow_tet_mesh.to(device=device, dtype=torch.float64)
        mesh.vert_coords = test_vert_coords
        l = HodgeOperators(mesh, metric=dual_complex).hodge_laplacian(k, "inv_star")
        return l.values.sum()

    assert torch.autograd.gradcheck(laplacian_fxn, (vert_coords,), fast_mode=True)
