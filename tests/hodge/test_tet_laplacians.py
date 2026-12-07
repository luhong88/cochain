import random

import pytest
import torch
from torch import Tensor

from cochain.boundary import BoundaryRestrictionCache, BoundarySelection
from cochain.complex import SimplicialMesh
from cochain.hodge.laplacians import MixedWeakLaplacianBlocks
from cochain.sparse.decoupled_tensor import SparseDecoupledTensor
from cochain.sparse.linalg.solvers import SuperLU

from ._hodge_utils import HodgeOperators

# (k, LaplacianMethod)
_ALL_MATRIX_CASES = [
    (0, "cotan"),
    (0, "up"),
    (1, "dense"),
    (1, "inv_star"),
    (1, "solver"),
    (2, "dense"),
    (2, "inv_star"),
    (2, "solver"),
    (3, "dense"),
    (3, "inv_star"),
    (3, "solver"),
]

# (k, component, LaplacianMethod)
_ALL_AUTOGRAD_CASES = [
    (0, "full", "cotan"),
    (0, "full", "up"),
    (1, "down", "dense"),
    (1, "down", "inv_star"),
    (1, "down", "mixed"),
    (1, "down", "solver"),
    (1, "up", None),
    (1, "full", "dense"),
    (1, "full", "inv_star"),
    (1, "full", "mixed"),
    (1, "full", "solver"),
    (2, "down", "dense"),
    (2, "down", "inv_star"),
    (2, "down", "mixed"),
    (2, "down", "solver"),
    (2, "up", None),
    (2, "full", "dense"),
    (2, "full", "inv_star"),
    (2, "full", "mixed"),
    (2, "full", "solver"),
    (3, "full", "dense"),
    (3, "full", "inv_star"),
    (3, "full", "mixed"),
    (3, "full", "solver"),
]


def _build_weak_op(
    ops: HodgeOperators,
    k: int,
    component: str,
    method: str | None,
    *,
    down_scale: float = 1.0,
    up_scale: float = 1.0,
):
    match component:
        case "full":
            return ops.weak_laplacian(
                k, method, down_scale=down_scale, up_scale=up_scale
            )
        case "down":
            return ops.weak_down_laplacian(k, method, down_scale=down_scale)
        case "up":
            return ops.weak_up_laplacian(k, up_scale=up_scale)
        case _:
            raise ValueError(f"Unknown component '{component}'.")


def _reduce_op(op: Tensor | SparseDecoupledTensor | MixedWeakLaplacianBlocks) -> Tensor:
    match op:
        case Tensor():
            return torch.sum(op)
        case MixedWeakLaplacianBlocks():
            return op.lhs.values.sum()
        case _:
            return op.values.sum()


@pytest.mark.parametrize("k, method", _ALL_MATRIX_CASES)
def test_sphere_homology_group_dims(k, method, two_tets_mesh: SimplicialMesh, device):
    bettis = (1, 0, 0, 0)
    mesh = two_tets_mesh.to(dtype=torch.float64, device=device)

    operator = HodgeOperators(mesh).weak_laplacian(k, method).to_dense()
    dim_ker = operator.shape[0] - torch.linalg.matrix_rank(operator)

    torch.testing.assert_close(dim_ker, torch.tensor(bettis[k], device=device))


@pytest.mark.parametrize("k, method", _ALL_MATRIX_CASES)
def test_torus_homology_group_dims(k, method, solid_torus_mesh: SimplicialMesh, device):
    bettis = (1, 1, 0, 0)
    mesh = solid_torus_mesh.to(dtype=torch.float64, device=device)

    operator = HodgeOperators(mesh).weak_laplacian(k, method).to_dense()
    dim_ker = operator.shape[0] - torch.linalg.matrix_rank(operator)

    torch.testing.assert_close(dim_ker, torch.tensor(bettis[k], device=device))


@pytest.mark.parametrize("k, method", _ALL_MATRIX_CASES)
def test_spherical_shell_absolute_and_relative_homology_group_dims(
    k,
    method,
    solid_spherical_shell_mesh: SimplicialMesh,
    solid_spherical_shell_inner_bc: BoundarySelection,
    solid_spherical_shell_outer_bc: BoundarySelection,
    device,
):
    abs_bettis = (1, 0, 1, 0)
    rel_bettis = (0, 1, 0, 1)
    mixed_rel_bettis = (0, 0, 0, 0)

    mesh = solid_spherical_shell_mesh.to(dtype=torch.float64, device=device)
    full_ops = HodgeOperators(mesh)
    abs_operator = full_ops.weak_laplacian(k, method).to_dense()

    bc_cases = [
        (BoundarySelection.from_absolute_bc(mesh), abs_bettis[k]),
        (BoundarySelection.from_relative_bc(mesh), rel_bettis[k]),
        (solid_spherical_shell_inner_bc.to(device), mixed_rel_bettis[k]),
        (solid_spherical_shell_outer_bc.to(device), mixed_rel_bettis[k]),
    ]

    for idx, (bc_sel, betti) in enumerate(bc_cases):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)
        operator = full_ops.restrict(bc_cache).weak_laplacian(k, method).to_dense()

        dim_ker = operator.shape[0] - torch.linalg.matrix_rank(operator)
        torch.testing.assert_close(dim_ker, torch.tensor(betti, device=device))

        # For the absolute BC, also check that the unrestricted original weak
        # Laplacian is identical to the restricted operator.
        if idx == 0:
            torch.testing.assert_close(operator, abs_operator)


def test_laplacian_0_equivalence(two_tets_mesh: SimplicialMesh, device):
    """
    Check consistency in weak 0-Laplacian construction methods.

    Check that the weak 0-Laplacians constructed using the cotan formula and
    the mass-1 matrix are equivalent (for a well-centered and Delaunay mesh).
    """
    ops = HodgeOperators(two_tets_mesh.to(device))

    l0_cotan = ops.weak_laplacian(0, laplacian_method="cotan").to_dense()
    l0_consistent = ops.weak_laplacian(0, laplacian_method="up").to_dense()

    torch.testing.assert_close(l0_cotan, l0_consistent)


@pytest.mark.parametrize("k, method", _ALL_MATRIX_CASES)
def test_laplacian_symmetry(k, method, two_tets_mesh: SimplicialMesh, device):
    """Test that the weak Laplacians are symmetric."""
    mesh = two_tets_mesh.to(device)

    weak_laplacian_i = HodgeOperators(mesh).weak_laplacian(k, method)
    weak_laplacian_i_T = weak_laplacian_i.T

    torch.testing.assert_close(
        weak_laplacian_i.to_dense(), weak_laplacian_i_T.to_dense()
    )


@pytest.mark.parametrize("k, method", _ALL_MATRIX_CASES)
def test_laplacian_PSD(k, method, two_tets_mesh: SimplicialMesh, device):
    """Test that the stiffness matrices are positive semi-definite."""
    mesh = two_tets_mesh.to(device)

    laplacian_i = HodgeOperators(mesh).weak_laplacian(k, method).to_dense()
    eigs = torch.linalg.eigvalsh(laplacian_i)

    assert eigs.min() >= -1e-6


@pytest.mark.parametrize("method", ["cotan", "up"])
def test_laplacian_0_kernel(method, two_tets_mesh: SimplicialMesh, device):
    mesh = two_tets_mesh.to(device)

    l0 = HodgeOperators(mesh).weak_laplacian(0, method)
    row_sum = l0.to_dense().sum(dim=-1)

    torch.testing.assert_close(row_sum, torch.zeros_like(row_sum))


@pytest.mark.parametrize(
    "k, component",
    [
        (1, "down"),
        (1, "full"),
        (2, "down"),
        (2, "full"),
        (3, "full"),
    ],
)
def test_mixed_formulation_forward_pass(
    k, component, solid_torus_mesh: SimplicialMesh, device
):
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    # Double precision is required for this test to pass.
    mesh = solid_torus_mesh.to(dtype=torch.float64, device=device)
    ops = HodgeOperators(mesh)

    l_dense = _build_weak_op(
        ops, k, component, "dense", down_scale=down_scale, up_scale=up_scale
    )
    l_block: MixedWeakLaplacianBlocks = _build_weak_op(
        ops, k, component, "mixed", down_scale=down_scale, up_scale=up_scale
    )

    x = torch.randn(l_dense.size(0), dtype=mesh.dtype, device=device)
    b_dense = l_dense @ x

    solver = SuperLU(l_block.mass_km1, backend="scipy")
    y = solver(l_block.build_codiff_rhs(x))
    b_mix = l_block.matvec_with_codiff(x, y)

    torch.testing.assert_close(b_mix, b_dense)


@pytest.mark.parametrize(
    "k, mesh_name",
    [
        (1, "two_tets_mesh"),
        (2, "solid_torus_mesh"),
        (3, "solid_torus_mesh"),
    ],
)
def test_mixed_formulation_linear_solve(k, mesh_name, request, device):
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mesh: SimplicialMesh = request.getfixturevalue(mesh_name).to(device)
    ops = HodgeOperators(mesh)

    l_dense = ops.weak_laplacian(
        k, laplacian_method="dense", down_scale=down_scale, up_scale=up_scale
    )
    l_block: MixedWeakLaplacianBlocks = ops.weak_laplacian(
        k, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
    )

    b = torch.randn(l_dense.size(0), dtype=mesh.dtype, device=device)
    x_dense = torch.linalg.solve(l_dense, b)

    solver = SuperLU(l_block.lhs, backend="scipy")
    x_full = solver(l_block.build_rhs(b))
    x_mix, y_mix = l_block.unpack_sol(x_full)

    torch.testing.assert_close(x_mix, x_dense)

    y_dense = ops.codifferential(k, codiff_method="dense") @ x_dense
    torch.testing.assert_close(y_mix, y_dense)


@pytest.mark.parametrize(
    "k, down_method",
    [
        (1, "inv_star"),
        (1, "dense"),
        (2, "dense"),
    ],
)
def test_laplacian_orthogonality(k, down_method, two_tets_mesh: SimplicialMesh, device):
    """Test that composing the up and down k-Laplacian gives zero."""
    ops = HodgeOperators(two_tets_mesh.to(dtype=torch.float64, device=device))

    l_down = ops.weak_down_laplacian(k, down_method=down_method).to_dense()
    l_up = ops.weak_up_laplacian(k).to_dense()
    m = ops.mass(k).to_dense()

    composition_1 = l_down @ torch.linalg.solve(m, l_up)
    composition_2 = l_up @ torch.linalg.solve(m, l_down)

    torch.testing.assert_close(composition_1, torch.zeros_like(composition_1))
    torch.testing.assert_close(composition_2, torch.zeros_like(composition_2))


def test_laplacian_1_curl_free(two_tets_mesh: SimplicialMesh, device):
    """The curl-curl 1-Laplacian annihilates a curl-free 1-cochain."""
    mesh = two_tets_mesh.to(device)
    ops = HodgeOperators(mesh)

    l1_curl_curl = ops.weak_up_laplacian(1)
    x0 = torch.randn(mesh.n_verts, dtype=mesh.dtype, device=mesh.device)
    # A gradient field is irrotational.
    x1_irrotational = ops.cbd(0) @ x0

    x1_zero = (l1_curl_curl @ x1_irrotational).to_dense()
    torch.testing.assert_close(x1_zero, torch.zeros_like(x1_zero))


@pytest.mark.parametrize("method", ["inv_star", "dense"])
def test_laplacian_1_div_free(method, two_tets_mesh: SimplicialMesh, device):
    """The grad-div 1-Laplacian annihilates a div-free 1-cochain."""
    mesh = two_tets_mesh.to(dtype=torch.float64, device=device)
    ops = HodgeOperators(mesh)

    l1_grad_div = ops.weak_down_laplacian(1, down_method=method)
    d1_T = ops.cbd(1).T.to_dense()
    m1 = ops.mass(1).to_dense()

    x2 = torch.randn(mesh.n_tris, dtype=mesh.dtype, device=mesh.device)
    # Generate a solenoidal 1-cochain as δ_2 @ x2 = inv_m1 @ d1_T @ m2 @ x2
    # (ignoring m2 since it gets absorbed by the random x2).
    x1_solenoidal = torch.linalg.solve(m1, d1_T @ x2)

    # The codifferentials satisfy the exactness relation δ_1 ∘ δ_2 = 0.
    x1_zero = (l1_grad_div @ x1_solenoidal).to_dense()
    torch.testing.assert_close(x1_zero, torch.zeros_like(x1_zero))


def test_laplacian_2_curl_free(two_tets_mesh: SimplicialMesh, device):
    """The curl-curl 2-Laplacian annihilates a curl-free 2-cochain."""
    # Double precision is required for this test to pass.
    mesh = two_tets_mesh.to(dtype=torch.float64, device=device)
    ops = HodgeOperators(mesh)

    l2_curl_curl = ops.weak_down_laplacian(2, down_method="dense")
    d2_T = ops.cbd(2).T.to_dense()
    m2 = ops.mass(2).to_dense()

    x3 = torch.randn(mesh.n_tets, dtype=mesh.dtype, device=mesh.device)
    # Generate a solenoidal 2-cochain as δ_3 @ x3 = inv_m2 @ d2_T @ m3 @ x3
    # (ignoring m3 since it gets absorbed by the random x3).
    x2_irrotational = torch.linalg.solve(m2, d2_T @ x3)

    # The codifferentials satisfy the exactness relation δ_2 ∘ δ_3 = 0.
    x2_zero = (l2_curl_curl @ x2_irrotational).to_dense()
    torch.testing.assert_close(x2_zero, torch.zeros_like(x2_zero))


def test_laplacian_2_div_free(two_tets_mesh: SimplicialMesh, device):
    """The grad-div component of the 2-Laplacian annihilates a div-free 2-cochain."""
    mesh = two_tets_mesh.to(device)
    ops = HodgeOperators(mesh)

    l2_grad_div = ops.weak_up_laplacian(2)
    x1 = torch.randn(mesh.n_edges, dtype=mesh.dtype, device=mesh.device)

    # The curl of a vector field is divergence-free.
    x2_solenoidal = ops.cbd(1) @ x1
    x2_zero = (l2_grad_div @ x2_solenoidal).to_dense()
    torch.testing.assert_close(x2_zero, torch.zeros_like(x2_zero))


@pytest.mark.parametrize(
    "k, method",
    [
        (1, "inv_star"),
        (1, "dense"),
        (2, "dense"),
        (3, "dense"),
    ],
)
def test_codiff_adjoint_relation(k, method, two_tets_mesh: SimplicialMesh, device):
    """Check that the k-codiff and the (k-1)-cbd operators are adjoints."""
    mesh = two_tets_mesh.to(device)
    ops = HodgeOperators(mesh)

    d_km1 = ops.cbd(k - 1)
    m_km1 = ops.star(k - 1) if method == "inv_star" else ops.mass(k - 1)
    m_k = ops.mass(k)
    codiff_k = ops.codifferential(k, codiff_method=method)

    x_km1 = torch.randn(mesh.n_splx[k - 1], dtype=mesh.dtype, device=mesh.device)
    x_k = torch.randn(mesh.n_splx[k], dtype=mesh.dtype, device=mesh.device)

    dot_1 = torch.dot(d_km1 @ x_km1, m_k @ x_k)
    dot_2 = torch.dot(x_km1, m_km1 @ (codiff_k @ x_k))

    torch.testing.assert_close(dot_1, dot_2)


def test_laplacian_1_boundary_restriction_routes(
    solid_torus_mesh: SimplicialMesh, device
):
    mesh = solid_torus_mesh.to(device)
    bc_sel = BoundarySelection.from_relative_bc(mesh)
    bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

    full_ops = HodgeOperators(mesh)
    ret_ops = full_ops.restrict(bc_cache)

    # The restricted down component must be assembled from restricted coboundaries
    # and mass matrices directly.
    l1_down_restricted = bc_cache.restrict_op(
        1, full_ops.weak_down_laplacian(1, down_method="inv_star")
    )
    l1_down_restricted_true = ret_ops.weak_down_laplacian(1, down_method="inv_star")
    assert not torch.allclose(
        l1_down_restricted.to_dense(), l1_down_restricted_true.to_dense()
    )

    # The restricted up component can be constructed by restricting the full
    # up component after the fact.
    l1_up_restricted = bc_cache.restrict_op(1, full_ops.weak_up_laplacian(1))
    l1_up_restricted_true = ret_ops.weak_up_laplacian(1)
    torch.testing.assert_close(
        l1_up_restricted.to_dense(), l1_up_restricted_true.to_dense()
    )


@pytest.mark.parametrize("k, component, method", _ALL_AUTOGRAD_CASES)
def test_laplacian_backward(
    k, component, method, two_tets_mesh: SimplicialMesh, device
):
    mesh = two_tets_mesh.detach().clone().to(device)
    mesh.requires_grad_()

    down_scale = 0.5 + random.random() if method == "mixed" else 1.0
    up_scale = 0.5 + random.random() if method == "mixed" else 1.0

    op = _build_weak_op(
        HodgeOperators(mesh),
        k,
        component,
        method,
        down_scale=down_scale,
        up_scale=up_scale,
    )
    _reduce_op(op).backward()

    assert mesh.grad is not None
    assert torch.isfinite(mesh.grad).all()


@pytest.mark.parametrize("k, component, method", _ALL_AUTOGRAD_CASES)
def test_laplacian_gradcheck(
    k, component, method, two_tets_mesh: SimplicialMesh, device
):
    # Scale the vertex coordinates by a factor of 1000 to improve numerical
    # precision for gradcheck.
    vert_coords = 1000.0 * two_tets_mesh.vert_coords.clone().to(
        dtype=torch.float64, device=device
    )
    vert_coords.requires_grad_()

    down_scale = 0.5 + random.random() if method == "mixed" else 1.0
    up_scale = 0.5 + random.random() if method == "mixed" else 1.0

    def laplacian_fxn(test_vert_coords):
        mesh = two_tets_mesh.to(device=device, dtype=torch.float64)
        mesh.vert_coords = test_vert_coords
        op = _build_weak_op(
            HodgeOperators(mesh),
            k,
            component,
            method,
            down_scale=down_scale,
            up_scale=up_scale,
        )
        return _reduce_op(op)

    # Use a nondet_tol since sparse-sparse matmul involves scatter_add_(). Because
    # scatter add is parallelized, the order in which different terms get added
    # can introduce non-deterministic noises/precision loss.
    assert torch.autograd.gradcheck(
        laplacian_fxn, (vert_coords,), fast_mode=True, nondet_tol=1e-7
    )


# TODO: add rotation/translation/scaling invariance tests
