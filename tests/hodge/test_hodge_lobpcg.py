import random

import pytest
import torch

from cochain.boundary import BoundaryRestrictionCache, BoundarySelection
from cochain.complex import SimplicialMesh
from cochain.datasets import synthetic_tet_meshes
from cochain.hodge.eigen import (
    LaplacianLOBPCGPrecondConfig,
    LOBPCGConfig,
    mixed_weak_laplacian_lobpcg,
)
from cochain.hodge.kernel import check_harmonic_basis
from cochain.sparse.linalg.eigen import canonicalize_eig_vec_signs, solve_dense_gep

from ._hodge_utils import HodgeOperators

# Since the eigensolver for mixed weak Hodge Laplacians always involve a sparse
# linear solve, we generally relax the assert_close() tolerance thresholds in
# this suite of tests to atol=1e-5.

itemize_backends = pytest.mark.parametrize(
    "backend",
    [
        pytest.param("scipy_splu", marks=[]),
        pytest.param(
            "cupy_splu", marks=[pytest.mark.gpu_only, pytest.mark.requires_cupy]
        ),
        pytest.param(
            "nvmath_direct_solver",
            marks=[pytest.mark.gpu_only, pytest.mark.requires_nvmath],
        ),
    ],
)


@pytest.fixture(scope="module")
def asym_sc_mesh() -> SimplicialMesh:
    """
    Generate an asymmetric version of the simple cubic lattice tet mesh.

    This fixture removes the symmetry/degeneracy in the Laplacian eigenvalue
    spectrum of the SC mesh in two ways: anisotropic scaling removes the cubic-symmetry
    eigenvalue degeneracies; fixed-seed jitter breaks the mirror symmetries that
    create sign ties in canonicalize_eig_vec_signs().
    """
    mesh = synthetic_tet_meshes.load_sc_mesh(dim=3)
    mesh.vert_coords.mul_(torch.tensor([1.0, 1.3, 1.7]))
    gen = torch.Generator().manual_seed(0)
    mesh.vert_coords.add_(
        0.1 * (2 * torch.rand(mesh.vert_coords.shape, generator=gen) - 1)
    )
    return mesh


def test_v0_shape_validation(asym_sc_mesh, device):
    ops = HodgeOperators(asym_sc_mesh.to(device))
    laplacian = ops.weak_down_laplacian(2, down_method="mixed")
    v0 = torch.randn(
        (laplacian.size(-1), 3), dtype=laplacian.dtype, device=laplacian.device
    )

    eig_vals, eig_vecs = mixed_weak_laplacian_lobpcg(
        laplacian, n=3, l=3, solver_type="scipy_splu", lobpcg_config=LOBPCGConfig(v0=v0)
    )
    assert eig_vals.shape == (3,)
    assert eig_vecs.shape == (laplacian.size(-1), 3)

    with pytest.raises(ValueError, match="v0 must have shape"):
        mixed_weak_laplacian_lobpcg(
            laplacian, n=3, l=3, lobpcg_config=LOBPCGConfig(v0=v0[:, :1])
        )

    with pytest.raises(ValueError, match="v0 must have shape"):
        mixed_weak_laplacian_lobpcg(
            laplacian, n=3, l=3, lobpcg_config=LOBPCGConfig(v0=v0[:5])
        )


@itemize_backends
def test_full_laplacian_forward(asym_sc_mesh, backend, device):
    ops = HodgeOperators(asym_sc_mesh.to(device, torch.float64))

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mixed_laplacian = ops.weak_laplacian(
        1, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
    )
    schur_complement = ops.weak_laplacian(
        1, laplacian_method="solver", down_scale=down_scale, up_scale=up_scale
    )

    eig_vals_true, eig_vecs_true = solve_dense_gep(
        schur_complement, mixed_laplacian.mass_k.to_dense()
    )

    l = 3

    # Test both largest=True and largest=False
    eig_vals_rev, eig_vecs_rev = mixed_weak_laplacian_lobpcg(
        mixed_laplacian,
        n=2 * l,
        l=l,
        solver_type=backend,
        lobpcg_config=LOBPCGConfig(largest=True),
    )
    eig_vals = torch.flip(eig_vals_rev, dims=(0,))
    eig_vecs = torch.flip(eig_vecs_rev, dims=(-1,))

    # If largest=True, lobpcg returns eigenvalues in descending order.
    torch.testing.assert_close(eig_vals, eig_vals_true[-l:])
    torch.testing.assert_close(
        canonicalize_eig_vec_signs(eig_vecs),
        canonicalize_eig_vec_signs(eig_vecs_true[:, -l:]),
        atol=1e-5,
        rtol=0.0,
    )

    eig_vals, eig_vecs = mixed_weak_laplacian_lobpcg(
        mixed_laplacian,
        n=2 * l,
        l=l,
        solver_type=backend,
        lobpcg_config=LOBPCGConfig(largest=False),
    )

    torch.testing.assert_close(eig_vals, eig_vals_true[:l])
    torch.testing.assert_close(
        canonicalize_eig_vec_signs(eig_vecs),
        canonicalize_eig_vec_signs(eig_vecs_true[:, :l]),
        atol=1e-5,
        rtol=0.0,
    )


def test_down_laplacian_forward(asym_sc_mesh, device):
    ops = HodgeOperators(asym_sc_mesh.to(device, torch.float64))
    down_scale = 0.5 + random.random()

    mixed_laplacian = ops.weak_down_laplacian(
        2, down_method="mixed", down_scale=down_scale
    )
    schur_complement = ops.weak_down_laplacian(
        2, down_method="solver", down_scale=down_scale
    )

    eig_vals_true, eig_vecs_true = solve_dense_gep(
        schur_complement, mixed_laplacian.mass_k.to_dense()
    )

    l = 3

    # Test only largest=True, since the down-component has a massive null space.
    eig_vals_rev, eig_vecs_rev = mixed_weak_laplacian_lobpcg(
        mixed_laplacian,
        n=2 * l,
        l=l,
        lobpcg_config=LOBPCGConfig(largest=True),
    )
    eig_vals = torch.flip(eig_vals_rev, dims=(0,))
    eig_vecs = torch.flip(eig_vecs_rev, dims=(-1,))

    # If largest=True, lobpcg returns eigenvalues in descending order.
    torch.testing.assert_close(eig_vals, eig_vals_true[-l:])
    torch.testing.assert_close(
        canonicalize_eig_vec_signs(eig_vecs),
        canonicalize_eig_vec_signs(eig_vecs_true[:, -l:]),
        atol=1e-5,
        rtol=0.0,
    )


@pytest.mark.gpu_only
@pytest.mark.requires_nvmath
def test_full_laplacian_forward_shifted_up_precond(asym_sc_mesh, device):
    ops = HodgeOperators(asym_sc_mesh.to(device, torch.float64))

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mixed_laplacian = ops.weak_laplacian(
        1, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
    )
    schur_complement = ops.weak_laplacian(
        1, laplacian_method="solver", down_scale=down_scale, up_scale=up_scale
    )

    eig_vals_true, eig_vecs_true = solve_dense_gep(
        schur_complement, mixed_laplacian.mass_k.to_dense()
    )

    l = 3

    # Test largest=False only
    eig_vals, eig_vecs = mixed_weak_laplacian_lobpcg(
        mixed_laplacian,
        n=2 * l,
        l=l,
        lobpcg_config=LOBPCGConfig(largest=False),
        precond_config=LaplacianLOBPCGPrecondConfig(
            method="shifted_up", star_k=ops.star(1)
        ),
    )

    torch.testing.assert_close(eig_vals, eig_vals_true[:l])
    torch.testing.assert_close(
        canonicalize_eig_vec_signs(eig_vecs),
        canonicalize_eig_vec_signs(eig_vecs_true[:, :l]),
        atol=1e-5,
        rtol=0.0,
    )


@pytest.mark.gpu_only
@pytest.mark.requires_nvmath
def test_full_laplacian_forward_shifted_lumped_precond(asym_sc_mesh, device):
    ops = HodgeOperators(asym_sc_mesh.to(device, torch.float64))

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mixed_laplacian = ops.weak_laplacian(
        1, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
    )
    schur_complement = ops.weak_laplacian(
        1, laplacian_method="solver", down_scale=down_scale, up_scale=up_scale
    )

    eig_vals_true, eig_vecs_true = solve_dense_gep(
        schur_complement, mixed_laplacian.mass_k.to_dense()
    )

    l = 3

    # Test largest=False only
    eig_vals, eig_vecs = mixed_weak_laplacian_lobpcg(
        mixed_laplacian,
        n=2 * l,
        l=l,
        lobpcg_config=LOBPCGConfig(largest=False),
        precond_config=LaplacianLOBPCGPrecondConfig(
            method="shifted_lumped",
            star_km1=ops.star(0),
            star_k=ops.star(1),
        ),
    )

    torch.testing.assert_close(eig_vals, eig_vals_true[:l])
    torch.testing.assert_close(
        canonicalize_eig_vec_signs(eig_vecs),
        canonicalize_eig_vec_signs(eig_vecs_true[:, :l]),
        atol=1e-5,
        rtol=0.0,
    )


def test_full_laplacian_eig_vals_backward(asym_sc_mesh, device):
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mesh = asym_sc_mesh.to(device, torch.float64)
    mesh.requires_grad_()

    l = 3

    # dense path
    ops_dense = HodgeOperators(mesh)
    schur_complement = ops_dense.weak_laplacian(
        1, laplacian_method="dense", down_scale=down_scale, up_scale=up_scale
    )
    eig_vals_true_all, eig_vecs_true_all = solve_dense_gep(
        schur_complement, ops_dense.mass(1).to_dense()
    )
    eig_vals_true = eig_vals_true_all[:l]

    eig_vals_rand = torch.randn_like(eig_vals_true)
    eig_vals_loss_true = torch.sum(eig_vals_true * eig_vals_rand)
    eig_vals_loss_true.backward()
    vert_coords_grad_true = mesh.grad.detach().clone()

    # sparse path
    mesh.grad = None
    mixed_laplacian = HodgeOperators(mesh).weak_laplacian(
        1, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
    )

    # Help the forward pass by using the dense path eigenvectors as initial guess.
    v0 = eig_vecs_true_all[:, : 2 * l].detach().clone()

    eig_vals, _ = mixed_weak_laplacian_lobpcg(
        mixed_laplacian,
        n=2 * l,
        l=l,
        lobpcg_config=LOBPCGConfig(largest=False, v0=v0),
    )

    eig_vals_loss = torch.sum(eig_vals * eig_vals_rand)
    eig_vals_loss.backward()
    vert_coords_grad = mesh.grad.detach().clone()

    torch.testing.assert_close(
        vert_coords_grad, vert_coords_grad_true, atol=1e-5, rtol=0.0
    )


def test_full_laplacian_eig_vecs_backward(asym_sc_mesh, device):
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mesh = asym_sc_mesh.to(device, torch.float64)
    l = 3

    # dense path
    ops = HodgeOperators(mesh)
    d_km1 = ops.cbd(0)
    d_k = ops.cbd(1)
    mass_km1_sp = ops.mass(0)
    mass_k_sp = ops.mass(1)
    mass_kp1_sp = ops.mass(2)

    schur_complement = ops.weak_laplacian(
        1, laplacian_method="dense", down_scale=down_scale, up_scale=up_scale
    )
    mass_k = mass_k_sp.to_dense()

    # Treat M_k and S_k as independent leaf tensors.
    schur_complement.requires_grad_()
    mass_k.requires_grad_()

    _, eig_vecs_true_all = solve_dense_gep(schur_complement, mass_k)
    eig_vecs_true = eig_vecs_true_all[:, :l]

    eig_vecs_rand = torch.randn_like(eig_vecs_true)
    eig_vecs_loss_true = torch.sum(eig_vecs_rand * eig_vecs_true, dim=0).abs().sum()
    eig_vecs_loss_true.backward()

    dLdS = schur_complement.grad.detach().clone()
    dLdM_k_rhs = mass_k.grad.detach().clone()

    with torch.no_grad():
        proj = eig_vecs_true @ eig_vecs_true.T @ mass_k
        dLdS_trunc = proj @ dLdS @ proj.T

        codiff_k = ops.codifferential(1, codiff_method="solver")
        d_km1_delta_k = d_km1 @ codiff_k

        dLdM_kp1_trunc = up_scale * d_k @ dLdS_trunc @ d_k.T
        dLdM_km1_trunc = -down_scale * codiff_k @ dLdS_trunc @ codiff_k.T

        dLdM_k_lhs_trunc = dLdS_trunc @ d_km1_delta_k.T + d_km1_delta_k @ dLdS_trunc
        dLdM_k_rhs_trunc = proj @ dLdM_k_rhs @ proj.T
        dLdM_k_trunc = dLdM_k_rhs_trunc + down_scale * dLdM_k_lhs_trunc

        dLdM_kp1_sp = dLdM_kp1_trunc[torch.unbind(mass_kp1_sp.pattern.idx_coo, dim=0)]
        dLdM_k_sp = dLdM_k_trunc[torch.unbind(mass_k_sp.pattern.idx_coo, dim=0)]
        dLdM_km1_sp = dLdM_km1_trunc[torch.unbind(mass_km1_sp.pattern.idx_coo, dim=0)]

    # sparse path
    laplacian = HodgeOperators(mesh).weak_laplacian(
        1, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
    )

    # Set the mass matrices as the leaf tensors for accumulating grad
    laplacian.mass_km1.requires_grad_()
    laplacian.mass_k.requires_grad_()
    laplacian.mass_kp1.requires_grad_()

    # Help the forward pass by using the dense path eigenvectors as initial guess.
    v0 = eig_vecs_true_all[:, : 2 * l].detach().clone()
    _, eig_vecs = mixed_weak_laplacian_lobpcg(
        laplacian,
        n=2 * l,
        l=l,
        eps=0,
        lobpcg_config=LOBPCGConfig(largest=False, v0=v0),
    )

    eig_vecs_loss = torch.sum(eig_vecs_rand * eig_vecs, dim=0).abs().sum()
    eig_vecs_loss.backward()

    dLdM_kp1 = laplacian.mass_kp1.grad.detach().clone()
    dLdM_k = laplacian.mass_k.grad.detach().clone()
    dLdM_km1 = laplacian.mass_km1.grad.detach().clone()

    torch.testing.assert_close(dLdM_km1, dLdM_km1_sp, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(dLdM_k, dLdM_k_sp, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(dLdM_kp1, dLdM_kp1_sp, atol=1e-5, rtol=0.0)


def test_full_laplacian_combined_backward(asym_sc_mesh, device):
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mesh = asym_sc_mesh.to(device, torch.float64)
    l = 3

    # dense path
    ops = HodgeOperators(mesh)
    d_km1 = ops.cbd(0)
    d_k = ops.cbd(1)
    mass_km1_sp = ops.mass(0)
    mass_k_sp = ops.mass(1)
    mass_kp1_sp = ops.mass(2)

    schur_complement = ops.weak_laplacian(
        1, laplacian_method="dense", down_scale=down_scale, up_scale=up_scale
    )
    mass_k = mass_k_sp.to_dense()

    # Treat M_k and S_k as independent leaf tensors.
    schur_complement.requires_grad_()
    mass_k.requires_grad_()

    eig_vals_true_all, eig_vecs_true_all = solve_dense_gep(schur_complement, mass_k)
    eig_vals_true = eig_vals_true_all[:l]
    eig_vecs_true = eig_vecs_true_all[:, :l]

    eig_vals_rand = torch.randn_like(eig_vals_true)
    eig_vecs_rand = torch.randn_like(eig_vecs_true)
    combined_loss_true = (
        torch.sum(eig_vals_rand * eig_vals_true)
        + torch.sum(eig_vecs_rand * eig_vecs_true, dim=0).abs().sum()
    )
    combined_loss_true.backward()

    dLdS = schur_complement.grad.detach().clone()
    dLdM_k_rhs = mass_k.grad.detach().clone()

    with torch.no_grad():
        proj = eig_vecs_true @ eig_vecs_true.T @ mass_k
        dLdS_trunc = proj @ dLdS @ proj.T

        codiff_k = ops.codifferential(1, codiff_method="solver")
        d_km1_delta_k = d_km1 @ codiff_k

        dLdM_kp1_trunc = up_scale * d_k @ dLdS_trunc @ d_k.T
        dLdM_km1_trunc = -down_scale * codiff_k @ dLdS_trunc @ codiff_k.T

        dLdM_k_lhs_trunc = dLdS_trunc @ d_km1_delta_k.T + d_km1_delta_k @ dLdS_trunc
        dLdM_k_rhs_trunc = proj @ dLdM_k_rhs @ proj.T
        dLdM_k_trunc = dLdM_k_rhs_trunc + down_scale * dLdM_k_lhs_trunc

        dLdM_kp1_sp = dLdM_kp1_trunc[torch.unbind(mass_kp1_sp.pattern.idx_coo, dim=0)]
        dLdM_k_sp = dLdM_k_trunc[torch.unbind(mass_k_sp.pattern.idx_coo, dim=0)]
        dLdM_km1_sp = dLdM_km1_trunc[torch.unbind(mass_km1_sp.pattern.idx_coo, dim=0)]

    # sparse path
    laplacian = HodgeOperators(mesh).weak_laplacian(
        1, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
    )

    # Set the mass matrices as the leaf tensors for accumulating grad
    laplacian.mass_km1.requires_grad_()
    laplacian.mass_k.requires_grad_()
    laplacian.mass_kp1.requires_grad_()

    # Help the forward pass by using the dense path eigenvectors as initial guess.
    v0 = eig_vecs_true_all[:, : 2 * l].detach().clone()
    eig_vals, eig_vecs = mixed_weak_laplacian_lobpcg(
        laplacian,
        n=2 * l,
        l=l,
        eps=0,
        lobpcg_config=LOBPCGConfig(largest=False, v0=v0),
    )

    combined_loss = (
        torch.sum(eig_vals_rand * eig_vals)
        + torch.sum(eig_vecs_rand * eig_vecs, dim=0).abs().sum()
    )
    combined_loss.backward()

    dLdM_kp1 = laplacian.mass_kp1.grad.detach().clone()
    dLdM_k = laplacian.mass_k.grad.detach().clone()
    dLdM_km1 = laplacian.mass_km1.grad.detach().clone()

    torch.testing.assert_close(dLdM_km1, dLdM_km1_sp, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(dLdM_k, dLdM_k_sp, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(dLdM_kp1, dLdM_kp1_sp, atol=1e-5, rtol=0.0)


def test_lorentzian_regularization_smoke(asym_sc_mesh, device):
    mesh = asym_sc_mesh.to(device, torch.float64)
    mesh.requires_grad_()

    mixed_laplacian = HodgeOperators(mesh).weak_down_laplacian(2, down_method="mixed")

    l = 3

    eig_vals, eig_vecs = mixed_weak_laplacian_lobpcg(
        mixed_laplacian,
        n=2 * l,
        l=l,
        lobpcg_config=LOBPCGConfig(largest=False),
    )

    loss = eig_vals.sum() + eig_vecs.sum()
    loss.backward()

    assert mesh.grad is not None
    assert not torch.isnan(mesh.grad).any()
    assert not torch.all(mesh.grad == 0)


@itemize_backends
def test_asym_sc_mesh_abs_and_rel_homology_group(
    asym_sc_mesh, simple_sc_disjoint_tris_bc: BoundarySelection, backend, device
):
    mesh = asym_sc_mesh.to(device, torch.float64)
    full_ops = HodgeOperators(mesh)

    bc_cases = [
        (BoundarySelection.from_absolute_bc(mesh), 0),
        (BoundarySelection.from_relative_bc(mesh), 0),
        (simple_sc_disjoint_tris_bc.to(device), 1),
    ]

    for bc_sel, expected_betti in bc_cases:
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)
        ret_ops = full_ops.restrict(bc_cache)
        mixed_l1 = ret_ops.weak_laplacian(1, laplacian_method="mixed")

        l = 3
        eig_vals, eig_vecs = mixed_weak_laplacian_lobpcg(
            mixed_l1,
            n=2 * l,
            l=l,
            solver_type=backend,
            lobpcg_config=LOBPCGConfig(largest=False),
        )

        # Validate the harmonic basis, its orthogonality, and the spectral gap.
        diagnostics = check_harmonic_basis(
            betti=expected_betti,
            eig_vals=eig_vals,
            eig_vecs=eig_vecs,
            cbd_km1=ret_ops.cbd(0),
            cbd_k=ret_ops.cbd(1),
            mass_k=ret_ops.mass(1),
            gap_atol=1e-5,
            on_failure="raise",
        )
        assert diagnostics.basis.shape == (ret_ops.n_splx(1), expected_betti)
