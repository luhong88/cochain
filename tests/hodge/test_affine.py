import random

import pytest
import torch
from einops import einsum

from cochain.boundary import BoundaryRestrictionCache, BoundarySelection
from cochain.complex import SimplicialMesh
from cochain.hodge.affine import (
    AffineMixedGaugeFixedSystem,
    AffineSchurGaugeFixedSystem,
    AffineUpGaugeFixedSystem,
    HodgeBoundaryData,
)
from cochain.hodge.gauge import GaugeFixedSystem, MixedGaugeFixedSystem
from cochain.sparse.decoupled_tensor import SparseDecoupledTensor
from cochain.sparse.linalg.solvers import SuperLU

from ._hodge_utils import HodgeOperators


def test_affine_up_zero_boundary_data(flat_annulus_mesh, device):
    """Test that the AffineUpGaugeFixedSystem with zero HodgeBoundaryData reproduces the GaugeFixedSystem."""
    mesh = flat_annulus_mesh.to(dtype=torch.float64, device=device)

    k = 0
    ch_dims = (3,)

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
        ),
        (1, 0),
    ):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="barycentric")
        retained_ops = full_ops.restrict(bc_cache)

        full_s_k = full_ops.weak_laplacian(k, laplacian_method="inv_star")
        full_m_k = full_ops.mass(k)

        retained_s_k = retained_ops.weak_laplacian(k, laplacian_method="inv_star")
        retained_m_k = retained_ops.mass(k)
        kernel = retained_ops.harmonic_basis(k, betti, op=retained_s_k)

        full_volume_load = torch.randn(
            (full_ops.n_splx(k), *ch_dims),
            dtype=retained_m_k.dtype,
            device=retained_m_k.device,
        )
        retained_volume_load = bc_sel.extract_retained(k, full_volume_load)
        gauge_constraint = torch.randn(
            (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
        )

        # The gauge fixed system operates on the restricted complex only.
        gauge_sys = GaugeFixedSystem(retained_s_k, retained_m_k, kernel)
        gauge_solver = SuperLU(gauge_sys.lhs, backend="scipy")
        gauge_rhs, _ = gauge_sys.build_rhs(
            retained_volume_load, gauge_constraint, incompatibility="project"
        )
        gauge_sol = gauge_solver(gauge_rhs)
        gauge_primary_sol, gauge_lagrange_mult = gauge_sys.unpack_sol(gauge_sol)

        # The affine system returns solutions on the full complex, which we compare
        # against the gauge fixed system solutions after restriction.
        affine_sys = AffineUpGaugeFixedSystem(k, bc_sel, gauge_sys, full_s_k, full_m_k)
        bc_data = HodgeBoundaryData()
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")
        affine_load = affine_sys.build_rhs(
            full_volume_load, bc_data, gauge_constraint, incompatibility="project"
        )
        affine_sol = affine_solver(affine_load.rhs)
        affine_primary_sol, affine_lagrange_mult = affine_sys.reconstruct_sol(
            affine_sol, affine_load
        )
        retained_affine_primary_sol = bc_sel.extract_retained(k, affine_primary_sol)

        torch.testing.assert_close(retained_affine_primary_sol, gauge_primary_sol)
        torch.testing.assert_close(affine_lagrange_mult, gauge_lagrange_mult)


def test_affine_schur_zero_boundary_data(solid_spherical_shell_mesh, device):
    """Test that the AffineSchurGaugeFixedSystem with zero HodgeBoundaryData reproduces the GaugeFixedSystem."""
    mesh = solid_spherical_shell_mesh.to(dtype=torch.float64, device=device)

    k = 1
    ch_dims = (3,)

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
        ),
        (0, 1),
    ):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="consistent")
        retained_ops = full_ops.restrict(bc_cache)

        full_m_km1 = full_ops.star(k - 1)
        full_m_k = full_ops.mass(k)
        full_m_kp1 = full_ops.mass(k + 1)

        retained_s_k = retained_ops.weak_laplacian(
            k, laplacian_method="inv_star", down_scale=down_scale, up_scale=up_scale
        )
        retained_m_km1 = retained_ops.star(k - 1)
        retained_m_k = retained_ops.mass(k)
        kernel = retained_ops.harmonic_basis(
            k, betti, op=retained_s_k, down_scale=down_scale, up_scale=up_scale
        )

        full_volume_load = torch.randn(
            (full_ops.n_splx(k), *ch_dims),
            dtype=retained_m_k.dtype,
            device=retained_m_k.device,
        )
        retained_volume_load = bc_sel.extract_retained(k, full_volume_load)
        gauge_constraint = torch.randn(
            (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
        )

        gauge_sys = GaugeFixedSystem(retained_s_k, retained_m_k, kernel)
        gauge_solver = SuperLU(gauge_sys.lhs, backend="scipy")
        gauge_rhs, _ = gauge_sys.build_rhs(
            retained_volume_load, gauge_constraint, incompatibility="project"
        )
        gauge_sol = gauge_solver(gauge_rhs)
        gauge_primary_sol, gauge_lagrange_mult = gauge_sys.unpack_sol(gauge_sol)

        affine_sys = AffineSchurGaugeFixedSystem(
            k,
            bc_sel,
            gauge_sys,
            cbd_km1=full_ops.cbd(k - 1),
            cbd_km1_retained=retained_ops.cbd(k - 1),
            cbd_k=full_ops.cbd(k),
            mass_km1=full_m_km1,
            mass_km1_retained=retained_m_km1,
            mass_k=full_m_k,
            mass_kp1=full_m_kp1,
            down_scale=down_scale,
            up_scale=up_scale,
        )
        bc_data = HodgeBoundaryData()
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")
        affine_load = affine_sys.build_rhs(
            full_volume_load, bc_data, gauge_constraint, incompatibility="project"
        )
        affine_sol = affine_solver(affine_load.rhs)
        affine_primary_sol, affine_lagrange_mult = affine_sys.reconstruct_sol(
            affine_sol, affine_load
        )
        retained_affine_primary_sol = bc_sel.extract_retained(k, affine_primary_sol)

        torch.testing.assert_close(retained_affine_primary_sol, gauge_primary_sol)
        torch.testing.assert_close(affine_lagrange_mult, gauge_lagrange_mult)


def test_affine_mixed_zero_boundary_data(solid_spherical_shell_mesh, device):
    """Test that the AffineMixedGaugeFixedSystem with zero HodgeBoundaryData reproduces the MixedGaugeFixedSystem."""
    mesh = solid_spherical_shell_mesh.to(dtype=torch.float64, device=device)

    k = 2
    ch_dims = (3,)

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
        ),
        (1, 0),
    ):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="consistent")
        retained_ops = full_ops.restrict(bc_cache)

        full_m_km1 = full_ops.mass(k - 1)
        full_m_k = full_ops.mass(k)
        full_m_kp1 = full_ops.mass(k + 1)

        retained_s_k = retained_ops.weak_laplacian(
            k, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
        )
        retained_m_k = retained_ops.mass(k)
        kernel = retained_ops.harmonic_basis(
            k, betti, harmonic_method="solver", down_scale=down_scale, up_scale=up_scale
        )

        full_volume_load = torch.randn(
            (full_ops.n_splx(k), *ch_dims),
            dtype=retained_m_k.dtype,
            device=retained_m_k.device,
        )
        retained_volume_load = bc_sel.extract_retained(k, full_volume_load)
        gauge_constraint = torch.randn(
            (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
        )

        gauge_sys = MixedGaugeFixedSystem(retained_s_k, kernel)
        gauge_solver = SuperLU(gauge_sys.lhs, backend="scipy")
        gauge_rhs, _ = gauge_sys.build_rhs(
            retained_volume_load, None, gauge_constraint, incompatibility="project"
        )
        gauge_sol = gauge_solver(gauge_rhs)
        gauge_primary_sol, gauge_aux_sol, gauge_lagrange_mult = gauge_sys.unpack_sol(
            gauge_sol
        )

        affine_sys = AffineMixedGaugeFixedSystem(
            k,
            bc_sel,
            gauge_sys,
            cbd_km1=full_ops.cbd(k - 1),
            cbd_k=full_ops.cbd(k),
            mass_km1=full_m_km1,
            mass_k=full_m_k,
            mass_kp1=full_m_kp1,
        )
        bc_data = HodgeBoundaryData()
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")
        affine_load = affine_sys.build_rhs(
            full_volume_load, bc_data, gauge_constraint, incompatibility="project"
        )
        affine_sol = affine_solver(affine_load.rhs)
        affine_primary_sol, affine_aux_sol, affine_lagrange_mult = (
            affine_sys.reconstruct_sol(affine_sol, affine_load)
        )
        retained_affine_primary_sol = bc_sel.extract_retained(k, affine_primary_sol)
        retained_affine_aux_sol = bc_sel.extract_retained(k - 1, affine_aux_sol)

        torch.testing.assert_close(retained_affine_primary_sol, gauge_primary_sol)
        torch.testing.assert_close(retained_affine_aux_sol, gauge_aux_sol)
        torch.testing.assert_close(affine_lagrange_mult, gauge_lagrange_mult)


def test_affine_up_lift_independence(flat_annulus_mesh, device):
    mesh = flat_annulus_mesh.to(dtype=torch.float64, device=device)

    k = 0
    ch_dims = (3,)

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
        ),
        (1, 0),
    ):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="barycentric")
        retained_ops = full_ops.restrict(bc_cache)

        full_s_k = full_ops.weak_laplacian(k, laplacian_method="inv_star")
        full_m_k = full_ops.mass(k)

        retained_s_k = retained_ops.weak_laplacian(k, laplacian_method="inv_star")
        retained_m_k = retained_ops.mass(k)
        kernel = retained_ops.harmonic_basis(k, betti, op=retained_s_k)

        full_volume_load = torch.randn(
            (full_ops.n_splx(k), *ch_dims),
            dtype=retained_m_k.dtype,
            device=retained_m_k.device,
        )
        gauge_constraint = torch.randn(
            (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
        )

        gauge_sys = GaugeFixedSystem(retained_s_k, retained_m_k, kernel)
        affine_sys = AffineUpGaugeFixedSystem(k, bc_sel, gauge_sys, full_s_k, full_m_k)
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")

        primary_lift = torch.randn(
            (full_ops.n_splx(k), *ch_dims), dtype=mesh.dtype, device=mesh.device
        )
        primary_essential_bd_coeff = bc_sel.extract_constrained(k, primary_lift)

        # Zero-interior lift.
        bc_data_1 = HodgeBoundaryData(
            primary_essential_bd_coef=primary_essential_bd_coeff
        )
        affine_load_1 = affine_sys.build_rhs(
            full_volume_load, bc_data_1, gauge_constraint, incompatibility="project"
        )
        affine_sol_1 = affine_solver(affine_load_1.rhs)
        affine_primary_sol_1, affine_lagrange_mult_1 = affine_sys.reconstruct_sol(
            affine_sol_1, affine_load_1
        )

        # Arbitrary nonsmooth lift.
        bc_data_2 = HodgeBoundaryData(primary_lift=primary_lift)
        affine_load_2 = affine_sys.build_rhs(
            full_volume_load, bc_data_2, gauge_constraint, incompatibility="project"
        )
        affine_sol_2 = affine_solver(affine_load_2.rhs)
        affine_primary_sol_2, affine_lagrange_mult_2 = affine_sys.reconstruct_sol(
            affine_sol_2, affine_load_2
        )

        torch.testing.assert_close(
            bc_sel.extract_constrained(k, affine_primary_sol_1),
            primary_essential_bd_coeff,
        )
        torch.testing.assert_close(
            bc_sel.extract_constrained(k, affine_primary_sol_2),
            primary_essential_bd_coeff,
        )

        torch.testing.assert_close(affine_primary_sol_1, affine_primary_sol_2)
        torch.testing.assert_close(affine_lagrange_mult_1, affine_lagrange_mult_2)

        # Also test the total field gauge condition.
        kernel_lifted = bc_sel.embed_retained(k, kernel)
        proj = einsum(
            kernel_lifted,
            full_m_k @ affine_primary_sol_1,
            "k_splx b_k, k_splx ... -> b_k ...",
        )
        torch.testing.assert_close(proj, gauge_constraint)


def test_affine_schur_lift_independence(solid_spherical_shell_mesh, device):
    mesh = solid_spherical_shell_mesh.to(dtype=torch.float64, device=device)

    k = 1
    ch_dims = (3,)

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
        ),
        (0, 1),
    ):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="consistent")
        retained_ops = full_ops.restrict(bc_cache)

        full_m_km1 = full_ops.star(k - 1)
        full_m_k = full_ops.mass(k)
        full_m_kp1 = full_ops.mass(k + 1)

        retained_s_k = retained_ops.weak_laplacian(
            k, laplacian_method="inv_star", down_scale=down_scale, up_scale=up_scale
        )
        retained_m_km1 = retained_ops.star(k - 1)
        retained_m_k = retained_ops.mass(k)
        kernel = retained_ops.harmonic_basis(
            k, betti, op=retained_s_k, down_scale=down_scale, up_scale=up_scale
        )

        full_volume_load = torch.randn(
            (full_ops.n_splx(k), *ch_dims),
            dtype=retained_m_k.dtype,
            device=retained_m_k.device,
        )
        gauge_constraint = torch.randn(
            (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
        )

        gauge_sys = GaugeFixedSystem(retained_s_k, retained_m_k, kernel)
        affine_sys = AffineSchurGaugeFixedSystem(
            k,
            bc_sel,
            gauge_sys,
            cbd_km1=full_ops.cbd(k - 1),
            cbd_km1_retained=retained_ops.cbd(k - 1),
            cbd_k=full_ops.cbd(k),
            mass_km1=full_m_km1,
            mass_km1_retained=retained_m_km1,
            mass_k=full_m_k,
            mass_kp1=full_m_kp1,
            down_scale=down_scale,
            up_scale=up_scale,
        )
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")

        primary_lift = torch.randn(
            (full_ops.n_splx(k), *ch_dims), dtype=mesh.dtype, device=mesh.device
        )
        primary_essential_bd_coeff = bc_sel.extract_constrained(k, primary_lift)
        aux_lift = torch.randn(
            (full_ops.n_splx(k - 1), *ch_dims), dtype=mesh.dtype, device=mesh.device
        )
        aux_essential_bd_coeff = bc_sel.extract_constrained(k - 1, aux_lift)

        bc_data_1 = HodgeBoundaryData(
            primary_essential_bd_coef=primary_essential_bd_coeff,
            aux_essential_bd_coef=aux_essential_bd_coeff,
        )
        affine_load_1 = affine_sys.build_rhs(
            full_volume_load, bc_data_1, gauge_constraint, incompatibility="project"
        )
        affine_sol_1 = affine_solver(affine_load_1.rhs)
        affine_primary_sol_1, affine_lagrange_mult_1 = affine_sys.reconstruct_sol(
            affine_sol_1, affine_load_1
        )

        bc_data_2 = HodgeBoundaryData(primary_lift=primary_lift, aux_lift=aux_lift)
        affine_load_2 = affine_sys.build_rhs(
            full_volume_load, bc_data_2, gauge_constraint, incompatibility="project"
        )
        affine_sol_2 = affine_solver(affine_load_2.rhs)
        affine_primary_sol_2, affine_lagrange_mult_2 = affine_sys.reconstruct_sol(
            affine_sol_2, affine_load_2
        )

        torch.testing.assert_close(
            bc_sel.extract_constrained(k, affine_primary_sol_1),
            primary_essential_bd_coeff,
        )
        torch.testing.assert_close(
            bc_sel.extract_constrained(k, affine_primary_sol_2),
            primary_essential_bd_coeff,
        )

        torch.testing.assert_close(affine_primary_sol_1, affine_primary_sol_2)
        torch.testing.assert_close(affine_lagrange_mult_1, affine_lagrange_mult_2)

        kernel_lifted = bc_sel.embed_retained(k, kernel)
        proj = einsum(
            kernel_lifted,
            full_m_k @ affine_primary_sol_1,
            "k_splx b_k, k_splx ... -> b_k ...",
        )
        torch.testing.assert_close(proj, gauge_constraint)


def test_affine_mixed_lift_independence(solid_spherical_shell_mesh, device):
    mesh = solid_spherical_shell_mesh.to(dtype=torch.float64, device=device)

    k = 2
    ch_dims = (3,)

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
        ),
        (1, 0),
    ):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="consistent")
        retained_ops = full_ops.restrict(bc_cache)

        full_m_km1 = full_ops.mass(k - 1)
        full_m_k = full_ops.mass(k)
        full_m_kp1 = full_ops.mass(k + 1)

        retained_s_k = retained_ops.weak_laplacian(
            k, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
        )
        retained_m_k = retained_ops.mass(k)
        kernel = retained_ops.harmonic_basis(
            k, betti, harmonic_method="solver", down_scale=down_scale, up_scale=up_scale
        )

        full_volume_load = torch.randn(
            (full_ops.n_splx(k), *ch_dims),
            dtype=retained_m_k.dtype,
            device=retained_m_k.device,
        )
        gauge_constraint = torch.randn(
            (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
        )

        gauge_sys = MixedGaugeFixedSystem(retained_s_k, kernel)
        affine_sys = AffineMixedGaugeFixedSystem(
            k,
            bc_sel,
            gauge_sys,
            cbd_km1=full_ops.cbd(k - 1),
            cbd_k=full_ops.cbd(k),
            mass_km1=full_m_km1,
            mass_k=full_m_k,
            mass_kp1=full_m_kp1,
        )
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")

        primary_lift = torch.randn(
            (full_ops.n_splx(k), *ch_dims), dtype=mesh.dtype, device=mesh.device
        )
        primary_essential_bd_coeff = bc_sel.extract_constrained(k, primary_lift)
        aux_lift = torch.randn(
            (full_ops.n_splx(k - 1), *ch_dims), dtype=mesh.dtype, device=mesh.device
        )
        aux_essential_bd_coeff = bc_sel.extract_constrained(k - 1, aux_lift)

        bc_data_1 = HodgeBoundaryData(
            primary_essential_bd_coef=primary_essential_bd_coeff,
            aux_essential_bd_coef=aux_essential_bd_coeff,
        )
        affine_load_1 = affine_sys.build_rhs(
            full_volume_load, bc_data_1, gauge_constraint, incompatibility="project"
        )
        affine_sol_1 = affine_solver(affine_load_1.rhs)
        affine_primary_sol_1, affine_aux_sol_1, affine_lagrange_mult_1 = (
            affine_sys.reconstruct_sol(affine_sol_1, affine_load_1)
        )

        bc_data_2 = HodgeBoundaryData(primary_lift=primary_lift, aux_lift=aux_lift)
        affine_load_2 = affine_sys.build_rhs(
            full_volume_load, bc_data_2, gauge_constraint, incompatibility="project"
        )
        affine_sol_2 = affine_solver(affine_load_2.rhs)
        affine_primary_sol_2, affine_aux_sol_2, affine_lagrange_mult_2 = (
            affine_sys.reconstruct_sol(affine_sol_2, affine_load_2)
        )

        torch.testing.assert_close(
            bc_sel.extract_constrained(k, affine_primary_sol_1),
            primary_essential_bd_coeff,
        )
        torch.testing.assert_close(
            bc_sel.extract_constrained(k, affine_primary_sol_2),
            primary_essential_bd_coeff,
        )

        torch.testing.assert_close(
            bc_sel.extract_constrained(k - 1, affine_aux_sol_1),
            aux_essential_bd_coeff,
        )
        torch.testing.assert_close(
            bc_sel.extract_constrained(k - 1, affine_aux_sol_2),
            aux_essential_bd_coeff,
        )

        torch.testing.assert_close(affine_primary_sol_1, affine_primary_sol_2)
        torch.testing.assert_close(affine_aux_sol_1, affine_aux_sol_2)
        torch.testing.assert_close(affine_lagrange_mult_1, affine_lagrange_mult_2)

        kernel_lifted = bc_sel.embed_retained(k, kernel)
        proj = einsum(
            kernel_lifted,
            full_m_k @ affine_primary_sol_1,
            "k_splx b_k, k_splx ... -> b_k ...",
        )
        torch.testing.assert_close(proj, gauge_constraint)


@pytest.mark.parametrize("primary_load_type", ["compatible", "incompatible"])
@pytest.mark.parametrize("gauge_constraint_is_zero", [True, False])
def test_affine_up_arbitrary_boundary_data(
    flat_annulus_mesh, primary_load_type, gauge_constraint_is_zero, device
):
    mesh = flat_annulus_mesh.to(dtype=torch.float64, device=device)

    k = 0
    ch_dims = (3,)

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
        ),
        (1, 0),
    ):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="barycentric")
        retained_ops = full_ops.restrict(bc_cache)

        full_s_k = full_ops.weak_laplacian(k, laplacian_method="inv_star")
        full_m_k = full_ops.mass(k)

        retained_s_k = retained_ops.weak_laplacian(k, laplacian_method="inv_star")
        retained_m_k = retained_ops.mass(k)
        kernel = retained_ops.harmonic_basis(k, betti, op=retained_s_k)
        kernel_lifted = bc_sel.embed_retained(k, kernel)

        # Start from a random primary solution and construct an affine system
        # that satisfies this solution.
        affine_primary_sol_true = torch.randn(
            (full_ops.n_splx(k), *ch_dims), dtype=mesh.dtype, device=mesh.device
        )

        # The gauge constraint target determines whether the primary solution
        # has a component in the kernel.
        if gauge_constraint_is_zero:
            gauge_constraint = None
            proj = einsum(
                kernel_lifted,
                kernel_lifted,
                full_m_k @ affine_primary_sol_true,
                "k_splx_i b_k, k_splx_j b_k, k_splx_j ... -> k_splx_i ...",
            )
            affine_primary_sol_true = affine_primary_sol_true - proj
        else:
            gauge_constraint = einsum(
                kernel_lifted,
                full_m_k @ affine_primary_sol_true,
                "k_splx b_k, k_splx ... -> b_k ...",
            )

        primary_essential_bd_coef = bc_sel.extract_constrained(
            k, affine_primary_sol_true
        )

        # Get the RHS/total load with a forward pass.
        total_load = full_s_k @ affine_primary_sol_true
        tau = 0.5 * torch.rand_like(total_load)

        # Partition the total load into the volume load and the primary natural
        # boundary load.
        volume_load = tau * total_load
        primary_natural_bd_load = (1.0 - tau) * total_load

        # The primary load compatibility determines whether the primary load has
        # a component in the kernel.
        if (primary_load_type == "incompatible") and (betti > 0):
            c = random.random()
            volume_load = volume_load + c * full_m_k @ kernel_lifted[:, [0]]
            lagrange_mult_true = c * torch.ones(
                (betti, *ch_dims), dtype=mesh.dtype, device=device
            )
        else:
            lagrange_mult_true = torch.zeros(
                (betti, *ch_dims), dtype=mesh.dtype, device=device
            )

        gauge_sys = GaugeFixedSystem(retained_s_k, retained_m_k, kernel)
        affine_sys = AffineUpGaugeFixedSystem(k, bc_sel, gauge_sys, full_s_k, full_m_k)
        bc_data = HodgeBoundaryData(
            primary_essential_bd_coef=primary_essential_bd_coef,
            primary_natural_bd_load=primary_natural_bd_load,
        )
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")
        affine_load = affine_sys.build_rhs(
            volume_load,
            bc_data,
            gauge_constraint,
            incompatibility="project"
            if (primary_load_type == "incompatible")
            else "raise",
        )
        affine_sol = affine_solver(affine_load.rhs)
        affine_primary_sol, affine_lagrange_mult = affine_sys.reconstruct_sol(
            affine_sol, affine_load
        )

        torch.testing.assert_close(affine_primary_sol, affine_primary_sol_true)
        torch.testing.assert_close(affine_lagrange_mult, lagrange_mult_true)


@pytest.mark.parametrize("primary_load_type", ["compatible", "incompatible"])
@pytest.mark.parametrize("gauge_constraint_is_zero", [True, False])
def test_affine_schur_arbitrary_boundary_data(
    solid_spherical_shell_mesh, primary_load_type, gauge_constraint_is_zero, device
):
    mesh = solid_spherical_shell_mesh.to(dtype=torch.float64, device=device)

    k = 1
    ch_dims = (3,)

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
        ),
        (0, 1),
    ):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="consistent")
        retained_ops = full_ops.restrict(bc_cache)

        full_m_km1 = full_ops.star(k - 1)
        full_m_k = full_ops.mass(k)
        full_m_kp1 = full_ops.mass(k + 1)

        retained_s_k = retained_ops.weak_laplacian(
            k, laplacian_method="inv_star", down_scale=down_scale, up_scale=up_scale
        )
        retained_m_km1 = retained_ops.star(k - 1)
        retained_m_k = retained_ops.mass(k)
        kernel = retained_ops.harmonic_basis(
            k, betti, op=retained_s_k, down_scale=down_scale, up_scale=up_scale
        )
        kernel_lifted = bc_sel.embed_retained(k, kernel)

        affine_primary_sol_true = torch.randn(
            (full_ops.n_splx(k), *ch_dims), dtype=mesh.dtype, device=mesh.device
        )
        affine_aux_sol_true = torch.randn(
            (full_ops.n_splx(k - 1), *ch_dims), dtype=mesh.dtype, device=device
        )

        if gauge_constraint_is_zero:
            gauge_constraint = None
            proj = einsum(
                kernel_lifted,
                kernel_lifted,
                full_m_k @ affine_primary_sol_true,
                "k_splx_i b_k, k_splx_j b_k, k_splx_j ... -> k_splx_i ...",
            )
            affine_primary_sol_true = affine_primary_sol_true - proj
        else:
            gauge_constraint = einsum(
                kernel_lifted,
                full_m_k @ affine_primary_sol_true,
                "k_splx b_k, k_splx ... -> b_k ...",
            )

        primary_essential_bd_coef = bc_sel.extract_constrained(
            k, affine_primary_sol_true
        )
        aux_essential_bd_coef = bc_sel.extract_constrained(k - 1, affine_aux_sol_true)

        # Get the total load/RHS with a forward pass in the mixed formulation
        # (so as to avoid taking M_{k-1} inverse).
        total_load = down_scale * (
            full_m_k @ (full_ops.cbd(k - 1) @ affine_aux_sol_true)
        ) + up_scale * (
            full_ops.cbd(k).T
            @ (full_m_kp1 @ (full_ops.cbd(k) @ affine_primary_sol_true))
        )
        tau = 0.5 * torch.rand_like(total_load)

        volume_load = tau * total_load
        primary_natural_bd_load = (1.0 - tau) * total_load

        aux_natural_bd_load = -(full_m_km1 @ affine_aux_sol_true) + (
            full_ops.cbd(k - 1).T @ (full_m_k @ affine_primary_sol_true)
        )

        # The primary load compatibility determines whether the primary load has
        # a component in the kernel.
        if (primary_load_type == "incompatible") and (betti > 0):
            c = random.random()
            volume_load = volume_load + c * full_m_k @ kernel_lifted[:, [0]]
            lagrange_mult_true = c * torch.ones(
                (betti, *ch_dims), dtype=mesh.dtype, device=device
            )
        else:
            lagrange_mult_true = torch.zeros(
                (betti, *ch_dims), dtype=mesh.dtype, device=device
            )

        gauge_sys = GaugeFixedSystem(retained_s_k, retained_m_k, kernel)
        affine_sys = affine_sys = AffineSchurGaugeFixedSystem(
            k,
            bc_sel,
            gauge_sys,
            cbd_km1=full_ops.cbd(k - 1),
            cbd_km1_retained=retained_ops.cbd(k - 1),
            cbd_k=full_ops.cbd(k),
            mass_km1=full_m_km1,
            mass_km1_retained=retained_m_km1,
            mass_k=full_m_k,
            mass_kp1=full_m_kp1,
            down_scale=down_scale,
            up_scale=up_scale,
        )
        bc_data = HodgeBoundaryData(
            primary_essential_bd_coef=primary_essential_bd_coef,
            aux_essential_bd_coef=aux_essential_bd_coef,
            primary_natural_bd_load=primary_natural_bd_load,
            aux_natural_bd_load=aux_natural_bd_load,
        )
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")
        affine_load = affine_sys.build_rhs(
            volume_load,
            bc_data,
            gauge_constraint,
            incompatibility="project"
            if (primary_load_type == "incompatible")
            else "raise",
        )
        affine_sol = affine_solver(affine_load.rhs)
        affine_primary_sol, affine_lagrange_mult = affine_sys.reconstruct_sol(
            affine_sol, affine_load
        )

        torch.testing.assert_close(affine_primary_sol, affine_primary_sol_true)
        torch.testing.assert_close(affine_lagrange_mult, lagrange_mult_true)


@pytest.mark.parametrize("primary_load_type", ["compatible", "incompatible"])
@pytest.mark.parametrize("gauge_constraint_is_zero", [True, False])
def test_affine_mixed_arbitrary_boundary_data(
    solid_spherical_shell_mesh, primary_load_type, gauge_constraint_is_zero, device
):
    """Test that the AffineMixedGaugeFixedSystem with zero HodgeBoundaryData reproduces the MixedGaugeFixedSystem."""
    mesh = solid_spherical_shell_mesh.to(dtype=torch.float64, device=device)

    k = 2
    ch_dims = (3,)

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
        ),
        (1, 0),
    ):
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="consistent")
        retained_ops = full_ops.restrict(bc_cache)

        full_m_km1 = full_ops.mass(k - 1)
        full_m_k = full_ops.mass(k)
        full_m_kp1 = full_ops.mass(k + 1)

        retained_s_k = retained_ops.weak_laplacian(
            k, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
        )
        kernel = retained_ops.harmonic_basis(
            k, betti, harmonic_method="solver", down_scale=down_scale, up_scale=up_scale
        )
        kernel_lifted = bc_sel.embed_retained(k, kernel)

        affine_primary_sol_true = torch.randn(
            (full_ops.n_splx(k), *ch_dims), dtype=mesh.dtype, device=mesh.device
        )
        affine_aux_sol_true = torch.randn(
            (full_ops.n_splx(k - 1), *ch_dims), dtype=mesh.dtype, device=device
        )

        if gauge_constraint_is_zero:
            gauge_constraint = None
            proj = einsum(
                kernel_lifted,
                kernel_lifted,
                full_m_k @ affine_primary_sol_true,
                "k_splx_i b_k, k_splx_j b_k, k_splx_j ... -> k_splx_i ...",
            )
            affine_primary_sol_true = affine_primary_sol_true - proj
        else:
            gauge_constraint = einsum(
                kernel_lifted,
                full_m_k @ affine_primary_sol_true,
                "k_splx b_k, k_splx ... -> b_k ...",
            )

        primary_essential_bd_coef = bc_sel.extract_constrained(
            k, affine_primary_sol_true
        )
        aux_essential_bd_coef = bc_sel.extract_constrained(k - 1, affine_aux_sol_true)

        total_load = down_scale * (
            full_m_k @ (full_ops.cbd(k - 1) @ affine_aux_sol_true)
        ) + up_scale * (
            full_ops.cbd(k).T
            @ (full_m_kp1 @ (full_ops.cbd(k) @ affine_primary_sol_true))
        )
        tau = 0.5 * torch.rand_like(total_load)

        volume_load = tau * total_load
        primary_natural_bd_load = (1.0 - tau) * total_load

        aux_natural_bd_load = -(full_m_km1 @ affine_aux_sol_true) + (
            full_ops.cbd(k - 1).T @ (full_m_k @ affine_primary_sol_true)
        )

        # The primary load compatibility determines whether the primary load has
        # a component in the kernel.
        if (primary_load_type == "incompatible") and (betti > 0):
            c = random.random()
            volume_load = volume_load + c * full_m_k @ kernel_lifted[:, [0]]
            lagrange_mult_true = c * torch.ones(
                (betti, *ch_dims), dtype=mesh.dtype, device=device
            )
        else:
            lagrange_mult_true = torch.zeros(
                (betti, *ch_dims), dtype=mesh.dtype, device=device
            )

        gauge_sys = MixedGaugeFixedSystem(retained_s_k, kernel)
        affine_sys = affine_sys = AffineMixedGaugeFixedSystem(
            k,
            bc_sel,
            gauge_sys,
            cbd_km1=full_ops.cbd(k - 1),
            cbd_k=full_ops.cbd(k),
            mass_km1=full_m_km1,
            mass_k=full_m_k,
            mass_kp1=full_m_kp1,
        )
        bc_data = HodgeBoundaryData(
            primary_essential_bd_coef=primary_essential_bd_coef,
            aux_essential_bd_coef=aux_essential_bd_coef,
            primary_natural_bd_load=primary_natural_bd_load,
            aux_natural_bd_load=aux_natural_bd_load,
        )
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")
        affine_load = affine_sys.build_rhs(
            volume_load,
            bc_data,
            gauge_constraint,
            incompatibility="project"
            if (primary_load_type == "incompatible")
            else "raise",
        )
        affine_sol = affine_solver(affine_load.rhs)
        affine_primary_sol, affine_aux_sol, affine_lagrange_mult = (
            affine_sys.reconstruct_sol(affine_sol, affine_load)
        )

        torch.testing.assert_close(affine_primary_sol, affine_primary_sol_true)
        torch.testing.assert_close(affine_aux_sol, affine_aux_sol_true)
        torch.testing.assert_close(affine_lagrange_mult, lagrange_mult_true)
