import random

import pytest
import torch
from einops import einsum
from torch import Tensor

from cochain.boundary import BoundaryRestrictionCache, BoundarySelection
from cochain.complex import SimplicialMesh
from cochain.hodge.affine import (
    AffineMixedGaugeFixedSystem,
    AffineSchurGaugeFixedSystem,
    AffineUpGaugeFixedSystem,
    HodgeBoundaryData,
)
from cochain.hodge.gauge import GaugeFixedSystem, MixedGaugeFixedSystem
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
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")
        affine_load = affine_sys.build_rhs(
            full_volume_load, None, gauge_constraint, incompatibility="project"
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
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")
        affine_load = affine_sys.build_rhs(
            full_volume_load, None, gauge_constraint, incompatibility="project"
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
        affine_solver = SuperLU(affine_sys.lhs, backend="scipy")
        affine_load = affine_sys.build_rhs(
            full_volume_load, None, gauge_constraint, incompatibility="project"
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
    flat_annulus_mesh,
    flat_annulus_inner_bc,
    flat_annulus_outer_bc,
    primary_load_type,
    gauge_constraint_is_zero,
    device,
):
    mesh = flat_annulus_mesh.to(dtype=torch.float64, device=device)

    k = 0
    ch_dims = (3,)

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
            flat_annulus_inner_bc.to(device),
            flat_annulus_outer_bc.to(device),
        ),
        (1, 0, 0, 0),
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
    solid_spherical_shell_mesh,
    solid_spherical_shell_inner_bc,
    solid_spherical_shell_outer_bc,
    primary_load_type,
    gauge_constraint_is_zero,
    device,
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
            solid_spherical_shell_inner_bc.to(device),
            solid_spherical_shell_outer_bc.to(device),
        ),
        (0, 1, 0, 0),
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
    solid_spherical_shell_mesh,
    solid_spherical_shell_inner_bc,
    solid_spherical_shell_outer_bc,
    primary_load_type,
    gauge_constraint_is_zero,
    device,
):
    mesh = solid_spherical_shell_mesh.to(dtype=torch.float64, device=device)

    k = 2
    ch_dims = (3,)

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    for bc_sel, betti in zip(
        (
            BoundarySelection.from_absolute_bc(mesh),
            BoundarySelection.from_relative_bc(mesh),
            solid_spherical_shell_inner_bc.to(device),
            solid_spherical_shell_outer_bc.to(device),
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


def _shift_volume_load_for_strict_incompatibility(
    affine_sys: (
        AffineUpGaugeFixedSystem
        | AffineSchurGaugeFixedSystem
        | AffineMixedGaugeFixedSystem
    ),
    volume_load: Tensor,
    bc_data: HodgeBoundaryData,
    gauge_constraint: Tensor,
) -> Tensor:
    """Shift `volume_load` along the first harmonic mode so `compatibility.norm` is strictly positive."""
    with torch.no_grad():
        probe = affine_sys.build_rhs(
            volume_load, bc_data, gauge_constraint, incompatibility="project"
        )
        shift_sign = torch.where(probe.compatibility.kernel_proj[0] >= 0.0, 1.0, -1.0)
        kernel_lifted = affine_sys.bc_sel.embed_retained(
            affine_sys.k, affine_sys.gauge_sys.kernel[:, [0]]
        )
        incompat_shift = (
            2.0 * shift_sign.unsqueeze(0) * (affine_sys.mass_k @ kernel_lifted)
        )
    return (volume_load + incompat_shift).detach().clone().requires_grad_()


def test_affine_up_rhs_gradcheck(
    tent_mesh: SimplicialMesh, two_disjoint_tris_mesh: SimplicialMesh, device
):
    """Check AffineUpGaugeFixedSystem grad through volume load, boundary data, and gauge constraint."""
    k = 0
    ch_dims = (2,)

    # Case 1: b_0 = 0 with essential_bd_coef (embed_constrained lift path).
    mesh = tent_mesh.to(dtype=torch.float64, device=device)
    bc_sel = BoundarySelection.from_relative_bc(mesh)
    bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

    full_ops = HodgeOperators(mesh, metric="consistent")
    retained_ops = full_ops.restrict(bc_cache)

    full_s_0 = full_ops.weak_laplacian(k, laplacian_method="up")
    full_m_0 = full_ops.mass(k)
    retained_s_0 = retained_ops.weak_laplacian(k, laplacian_method="up")
    retained_m_0 = retained_ops.mass(k)
    kernel = retained_ops.harmonic_basis(k, 0)

    gauge_sys = GaugeFixedSystem(retained_s_0, retained_m_0, kernel)
    affine_sys = AffineUpGaugeFixedSystem(k, bc_sel, gauge_sys, full_s_0, full_m_0)
    solver = SuperLU(affine_sys.lhs, backend="scipy")

    n_constrained_0_splx = int(bc_sel.constrained_mask[k].sum().item())
    volume_load = torch.randn(
        (full_ops.n_splx(k), *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    primary_essential_bd_coef = torch.randn(
        (n_constrained_0_splx, *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    primary_natural_bd_load = torch.randn(
        (full_ops.n_splx(k), *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )

    def rhs_fxn_b0(test_volume_load, test_essential_bd_coef, test_natural_bd_load):
        bc_data = HodgeBoundaryData(
            primary_essential_bd_coef=test_essential_bd_coef,
            primary_natural_bd_load=test_natural_bd_load,
        )
        affine_load = affine_sys.build_rhs(test_volume_load, bc_data)
        sol = solver(affine_load.rhs)
        primary_sol, _ = affine_sys.reconstruct_sol(sol, affine_load)
        return primary_sol

    assert torch.autograd.gradcheck(
        rhs_fxn_b0,
        (volume_load, primary_essential_bd_coef, primary_natural_bd_load),
        fast_mode=True,
    )

    # Case 2: b_0 = 1 with explicit primary_lift (exercises nonzero lift_proj and compatibility).
    mesh_b1 = two_disjoint_tris_mesh.to(dtype=torch.float64, device=device)
    bd_mask = torch.zeros_like(mesh_b1.bd_edge_mask, dtype=torch.bool)
    bd_mask[0] = True
    bc_sel_b1 = BoundarySelection.from_tangential_bd_mask(mesh_b1, bd_mask)
    bc_cache_b1 = BoundaryRestrictionCache.from_mesh(mesh_b1, bc_sel_b1)

    full_ops_b1 = HodgeOperators(mesh_b1, metric="consistent")
    retained_ops_b1 = full_ops_b1.restrict(bc_cache_b1)

    full_s_0_b1 = full_ops_b1.weak_laplacian(k, laplacian_method="up")
    full_m_0_b1 = full_ops_b1.mass(k)
    retained_s_0_b1 = retained_ops_b1.weak_laplacian(k, laplacian_method="up")
    retained_m_0_b1 = retained_ops_b1.mass(k)
    kernel_b1 = retained_ops_b1.harmonic_basis(k, 1, op=retained_s_0_b1)

    gauge_sys_b1 = GaugeFixedSystem(retained_s_0_b1, retained_m_0_b1, kernel_b1)
    affine_sys_b1 = AffineUpGaugeFixedSystem(
        k, bc_sel_b1, gauge_sys_b1, full_s_0_b1, full_m_0_b1
    )
    solver_b1 = SuperLU(affine_sys_b1.lhs, backend="scipy")

    primary_lift = torch.randn(
        (full_ops_b1.n_splx(k), *ch_dims),
        dtype=mesh_b1.dtype,
        device=device,
        requires_grad=True,
    )
    primary_natural_bd_load_b1 = torch.randn(
        (full_ops_b1.n_splx(k), *ch_dims),
        dtype=mesh_b1.dtype,
        device=device,
        requires_grad=True,
    )
    gauge_constraint = torch.randn(
        (1, *ch_dims),
        dtype=mesh_b1.dtype,
        device=device,
        requires_grad=True,
    )
    volume_load_b1 = _shift_volume_load_for_strict_incompatibility(
        affine_sys_b1,
        torch.randn(
            (full_ops_b1.n_splx(k), *ch_dims), dtype=mesh_b1.dtype, device=device
        ),
        HodgeBoundaryData(
            primary_lift=primary_lift.detach(),
            primary_natural_bd_load=primary_natural_bd_load_b1.detach(),
        ),
        gauge_constraint.detach(),
    )

    def rhs_fxn_b1(
        test_volume_load,
        test_primary_lift,
        test_natural_bd_load,
        test_gauge_constraint,
    ):
        bc_data = HodgeBoundaryData(
            primary_lift=test_primary_lift,
            primary_natural_bd_load=test_natural_bd_load,
        )
        affine_load = affine_sys_b1.build_rhs(
            test_volume_load,
            bc_data,
            test_gauge_constraint,
            incompatibility="project",
        )
        sol = solver_b1(affine_load.rhs)
        primary_sol, lagrange_mult = affine_sys_b1.reconstruct_sol(sol, affine_load)
        return (
            primary_sol,
            lagrange_mult,
            affine_load.compatibility.kernel_proj,
            affine_load.compatibility.norm,
        )

    assert torch.autograd.gradcheck(
        rhs_fxn_b1,
        (
            volume_load_b1,
            primary_lift,
            primary_natural_bd_load_b1,
            gauge_constraint,
        ),
        fast_mode=True,
    )


@pytest.mark.parametrize("lift_mode", ["essential_coef", "explicit_lift"])
def test_affine_schur_rhs_gradcheck(
    simple_sc_mesh: SimplicialMesh,
    simple_sc_disjoint_tris_bc: BoundarySelection,
    lift_mode,
    device,
):
    """Check AffineSchurGaugeFixedSystem grad through volume load, boundary data, and gauge constraint (b_1 = 1)."""
    k = 1
    ch_dims = (2,)
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mesh = simple_sc_mesh.to(dtype=torch.float64, device=device)
    bc_sel = simple_sc_disjoint_tris_bc.to(device)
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
        k, 1, op=retained_s_k, down_scale=down_scale, up_scale=up_scale
    )

    gauge_sys = GaugeFixedSystem(retained_s_k, retained_m_k, kernel)
    affine_sys = AffineSchurGaugeFixedSystem(
        k=k,
        bc_sel=bc_sel,
        gauge_sys=gauge_sys,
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
    solver = SuperLU(affine_sys.lhs, backend="scipy")

    if lift_mode == "essential_coef":
        n_primary_bd = int(bc_sel.constrained_mask[k].sum().item())
        n_aux_bd = int(bc_sel.constrained_mask[k - 1].sum().item())
    else:
        n_primary_bd = full_ops.n_splx(k)
        n_aux_bd = full_ops.n_splx(k - 1)

    primary_bd = torch.randn(
        (n_primary_bd, *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    aux_bd = torch.randn(
        (n_aux_bd, *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    primary_natural_bd_load = torch.randn(
        (full_ops.n_splx(k), *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    aux_natural_bd_load = torch.randn(
        (full_ops.n_splx(k - 1), *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    gauge_constraint = torch.randn(
        (1, *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )

    def _make_bc_data(p_bd, a_bd, p_nat, a_nat):
        if lift_mode == "essential_coef":
            return HodgeBoundaryData(
                primary_essential_bd_coef=p_bd,
                aux_essential_bd_coef=a_bd,
                primary_natural_bd_load=p_nat,
                aux_natural_bd_load=a_nat,
            )
        return HodgeBoundaryData(
            primary_lift=p_bd,
            aux_lift=a_bd,
            primary_natural_bd_load=p_nat,
            aux_natural_bd_load=a_nat,
        )

    volume_load = _shift_volume_load_for_strict_incompatibility(
        affine_sys,
        torch.randn((full_ops.n_splx(k), *ch_dims), dtype=mesh.dtype, device=device),
        _make_bc_data(
            primary_bd.detach(),
            aux_bd.detach(),
            primary_natural_bd_load.detach(),
            aux_natural_bd_load.detach(),
        ),
        gauge_constraint.detach(),
    )

    def rhs_fxn(
        test_volume_load,
        test_primary_bd,
        test_aux_bd,
        test_primary_natural,
        test_aux_natural,
        test_gauge_constraint,
    ):
        bc_data = _make_bc_data(
            test_primary_bd,
            test_aux_bd,
            test_primary_natural,
            test_aux_natural,
        )
        affine_load = affine_sys.build_rhs(
            test_volume_load,
            bc_data,
            test_gauge_constraint,
            incompatibility="project",
        )
        sol = solver(affine_load.rhs)
        primary_sol, lagrange_mult = affine_sys.reconstruct_sol(sol, affine_load)
        return (
            primary_sol,
            lagrange_mult,
            affine_load.compatibility.kernel_proj,
            affine_load.compatibility.norm,
        )

    assert torch.autograd.gradcheck(
        rhs_fxn,
        (
            volume_load,
            primary_bd,
            aux_bd,
            primary_natural_bd_load,
            aux_natural_bd_load,
            gauge_constraint,
        ),
        fast_mode=True,
    )


@pytest.mark.parametrize("lift_mode", ["essential_coef", "explicit_lift"])
def test_affine_mixed_rhs_gradcheck(
    simple_sc_mesh: SimplicialMesh,
    simple_sc_disjoint_tris_bc: BoundarySelection,
    lift_mode,
    device,
):
    """Check AffineMixedGaugeFixedSystem grad through volume load, boundary data, and gauge constraint (b_1 = 1)."""
    k = 1
    ch_dims = (2,)
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mesh = simple_sc_mesh.to(dtype=torch.float64, device=device)
    bc_sel = simple_sc_disjoint_tris_bc.to(device)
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
        k, 1, harmonic_method="dense", down_scale=down_scale, up_scale=up_scale
    )

    gauge_sys = MixedGaugeFixedSystem(retained_s_k, kernel)
    affine_sys = AffineMixedGaugeFixedSystem(
        k=k,
        bc_sel=bc_sel,
        gauge_sys=gauge_sys,
        cbd_km1=full_ops.cbd(k - 1),
        cbd_k=full_ops.cbd(k),
        mass_km1=full_m_km1,
        mass_k=full_m_k,
        mass_kp1=full_m_kp1,
    )
    solver = SuperLU(affine_sys.lhs, backend="scipy")

    if lift_mode == "essential_coef":
        n_primary_bd = int(bc_sel.constrained_mask[k].sum().item())
        n_aux_bd = int(bc_sel.constrained_mask[k - 1].sum().item())
    else:
        n_primary_bd = full_ops.n_splx(k)
        n_aux_bd = full_ops.n_splx(k - 1)

    primary_bd = torch.randn(
        (n_primary_bd, *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    aux_bd = torch.randn(
        (n_aux_bd, *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    primary_natural_bd_load = torch.randn(
        (full_ops.n_splx(k), *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    aux_natural_bd_load = torch.randn(
        (full_ops.n_splx(k - 1), *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    gauge_constraint = torch.randn(
        (1, *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )

    def _make_bc_data(p_bd, a_bd, p_nat, a_nat):
        if lift_mode == "essential_coef":
            return HodgeBoundaryData(
                primary_essential_bd_coef=p_bd,
                aux_essential_bd_coef=a_bd,
                primary_natural_bd_load=p_nat,
                aux_natural_bd_load=a_nat,
            )
        return HodgeBoundaryData(
            primary_lift=p_bd,
            aux_lift=a_bd,
            primary_natural_bd_load=p_nat,
            aux_natural_bd_load=a_nat,
        )

    volume_load = _shift_volume_load_for_strict_incompatibility(
        affine_sys,
        torch.randn((full_ops.n_splx(k), *ch_dims), dtype=mesh.dtype, device=device),
        _make_bc_data(
            primary_bd.detach(),
            aux_bd.detach(),
            primary_natural_bd_load.detach(),
            aux_natural_bd_load.detach(),
        ),
        gauge_constraint.detach(),
    )

    def rhs_fxn(
        test_volume_load,
        test_primary_bd,
        test_aux_bd,
        test_primary_natural,
        test_aux_natural,
        test_gauge_constraint,
    ):
        bc_data = _make_bc_data(
            test_primary_bd,
            test_aux_bd,
            test_primary_natural,
            test_aux_natural,
        )
        affine_load = affine_sys.build_rhs(
            test_volume_load,
            bc_data,
            test_gauge_constraint,
            incompatibility="project",
        )
        sol = solver(affine_load.rhs)
        primary_sol, aux_sol, lagrange_mult = affine_sys.reconstruct_sol(
            sol, affine_load
        )
        return (
            primary_sol,
            aux_sol,
            lagrange_mult,
            affine_load.compatibility.kernel_proj,
            affine_load.compatibility.norm,
        )

    assert torch.autograd.gradcheck(
        rhs_fxn,
        (
            volume_load,
            primary_bd,
            aux_bd,
            primary_natural_bd_load,
            aux_natural_bd_load,
            gauge_constraint,
        ),
        fast_mode=True,
    )


@pytest.mark.parametrize("system_type", ["schur", "mixed"])
def test_affine_down_only_rhs_gradcheck(tent_mesh: SimplicialMesh, system_type, device):
    """Check down-only (cbd_k=None, mass_kp1=None) grad through RHS and boundary data (k = 2, b_2 = 1)."""
    k = 2
    ch_dims = (2,)
    down_scale = 0.5 + random.random()

    mesh = tent_mesh.to(dtype=torch.float64, device=device)
    bc_sel = BoundarySelection.from_relative_bc(mesh)
    bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

    full_ops = HodgeOperators(mesh, metric="consistent")
    retained_ops = full_ops.restrict(bc_cache)

    full_m_k = full_ops.mass(k)

    if system_type == "schur":
        retained_s_k = retained_ops.weak_laplacian(
            k, laplacian_method="inv_star", down_scale=down_scale
        )
        kernel = retained_ops.harmonic_basis(
            k, 1, op=retained_s_k, down_scale=down_scale
        )
        gauge_sys = GaugeFixedSystem(retained_s_k, retained_ops.mass(k), kernel)
        affine_sys = AffineSchurGaugeFixedSystem(
            k=k,
            bc_sel=bc_sel,
            gauge_sys=gauge_sys,
            cbd_km1=full_ops.cbd(k - 1),
            cbd_km1_retained=retained_ops.cbd(k - 1),
            cbd_k=None,
            mass_km1=full_ops.star(k - 1),
            mass_km1_retained=retained_ops.star(k - 1),
            mass_k=full_m_k,
            mass_kp1=None,
            down_scale=down_scale,
        )
    else:
        retained_s_k = retained_ops.weak_laplacian(
            k, laplacian_method="mixed", down_scale=down_scale
        )
        kernel = retained_ops.harmonic_basis(
            k, 1, harmonic_method="dense", down_scale=down_scale
        )
        gauge_sys = MixedGaugeFixedSystem(retained_s_k, kernel)
        affine_sys = AffineMixedGaugeFixedSystem(
            k=k,
            bc_sel=bc_sel,
            gauge_sys=gauge_sys,
            cbd_km1=full_ops.cbd(k - 1),
            cbd_k=None,
            mass_km1=full_ops.mass(k - 1),
            mass_k=full_m_k,
            mass_kp1=None,
        )

    solver = SuperLU(affine_sys.lhs, backend="scipy")

    n_constrained_km1 = int(bc_sel.constrained_mask[k - 1].sum().item())
    primary_lift = torch.randn(
        (full_ops.n_splx(k), *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    aux_essential_bd_coef = torch.randn(
        (n_constrained_km1, *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    aux_natural_bd_load = torch.randn(
        (full_ops.n_splx(k - 1), *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )
    gauge_constraint = torch.randn(
        (1, *ch_dims),
        dtype=mesh.dtype,
        device=device,
        requires_grad=True,
    )

    volume_load = _shift_volume_load_for_strict_incompatibility(
        affine_sys,
        torch.randn((full_ops.n_splx(k), *ch_dims), dtype=mesh.dtype, device=device),
        HodgeBoundaryData(
            primary_lift=primary_lift.detach(),
            aux_essential_bd_coef=aux_essential_bd_coef.detach(),
            aux_natural_bd_load=aux_natural_bd_load.detach(),
        ),
        gauge_constraint.detach(),
    )

    def rhs_fxn(
        test_volume_load,
        test_primary_lift,
        test_aux_essential,
        test_aux_natural,
        test_gauge_constraint,
    ):
        bc_data = HodgeBoundaryData(
            primary_lift=test_primary_lift,
            aux_essential_bd_coef=test_aux_essential,
            aux_natural_bd_load=test_aux_natural,
        )
        affine_load = affine_sys.build_rhs(
            test_volume_load,
            bc_data,
            test_gauge_constraint,
            incompatibility="project",
        )
        sol = solver(affine_load.rhs)
        unpacked = affine_sys.reconstruct_sol(sol, affine_load)
        return (
            *unpacked,
            affine_load.compatibility.kernel_proj,
            affine_load.compatibility.norm,
        )

    assert torch.autograd.gradcheck(
        rhs_fxn,
        (
            volume_load,
            primary_lift,
            aux_essential_bd_coef,
            aux_natural_bd_load,
            gauge_constraint,
        ),
        fast_mode=True,
    )


def test_affine_up_vert_coords_gradcheck(tent_mesh: SimplicialMesh, device):
    """Check AffineUpGaugeFixedSystem grad through mesh coordinates and essential boundary data (b_0 = 0)."""
    k = 0
    ch_dims = (2,)

    base_mesh = tent_mesh.to(dtype=torch.float64, device=device)
    vert_coords = (10.0 * base_mesh.vert_coords.clone()).requires_grad_()
    bc_sel = BoundarySelection.from_relative_bc(base_mesh)

    n_constrained_0_splx = int(bc_sel.constrained_mask[k].sum().item())
    volume_load = torch.randn(
        (base_mesh.n_splx[k], *ch_dims), dtype=torch.float64, device=device
    )
    primary_natural_bd_load = torch.randn(
        (base_mesh.n_splx[k], *ch_dims), dtype=torch.float64, device=device
    )
    primary_essential_bd_coef = torch.randn(
        (n_constrained_0_splx, *ch_dims),
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )

    def solve_fxn(test_vert_coords, test_primary_essential):
        mesh = base_mesh.clone()
        mesh.vert_coords = test_vert_coords
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="consistent")
        retained_ops = full_ops.restrict(bc_cache)

        full_s_0 = full_ops.weak_laplacian(k, laplacian_method="up")
        full_m_0 = full_ops.mass(k)
        retained_s_0 = retained_ops.weak_laplacian(k, laplacian_method="up")
        retained_m_0 = retained_ops.mass(k)

        gauge_sys = GaugeFixedSystem(
            retained_s_0, retained_m_0, retained_ops.harmonic_basis(k, 0)
        )
        affine_sys = AffineUpGaugeFixedSystem(k, bc_sel, gauge_sys, full_s_0, full_m_0)

        bc_data = HodgeBoundaryData(
            primary_essential_bd_coef=test_primary_essential,
            primary_natural_bd_load=primary_natural_bd_load,
        )
        affine_load = affine_sys.build_rhs(volume_load, bc_data)
        sol = SuperLU(affine_sys.lhs, backend="scipy")(affine_load.rhs)
        primary_sol, _ = affine_sys.reconstruct_sol(sol, affine_load)
        return primary_sol

    assert torch.autograd.gradcheck(
        solve_fxn,
        (vert_coords, primary_essential_bd_coef),
        fast_mode=True,
        nondet_tol=1e-7,
    )


@pytest.mark.parametrize("system_type", ["schur", "mixed"])
def test_affine_weak_laplacian_vert_coords_gradcheck(
    tent_mesh: SimplicialMesh, system_type, device
):
    """Check AffineSchur and AffineMixed grad through mesh coordinates and essential boundary data (k = 1, b_1 = 0)."""
    k = 1
    ch_dims = (2,)
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    base_mesh = tent_mesh.to(dtype=torch.float64, device=device)
    vert_coords = (10.0 * base_mesh.vert_coords.clone()).requires_grad_()
    bc_sel = BoundarySelection.from_relative_bc(base_mesh)

    n_constrained_k = int(bc_sel.constrained_mask[k].sum().item())
    n_constrained_km1 = int(bc_sel.constrained_mask[k - 1].sum().item())

    volume_load = torch.randn(
        (base_mesh.n_splx[k], *ch_dims), dtype=torch.float64, device=device
    )
    primary_natural_bd_load = torch.randn(
        (base_mesh.n_splx[k], *ch_dims), dtype=torch.float64, device=device
    )
    aux_natural_bd_load = torch.randn(
        (base_mesh.n_splx[k - 1], *ch_dims), dtype=torch.float64, device=device
    )
    primary_essential_bd_coef = torch.randn(
        (n_constrained_k, *ch_dims),
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    aux_essential_bd_coef = torch.randn(
        (n_constrained_km1, *ch_dims),
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )

    def solve_fxn(test_vert_coords, test_primary_essential, test_aux_essential):
        mesh = base_mesh.clone()
        mesh.vert_coords = test_vert_coords
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="consistent")
        retained_ops = full_ops.restrict(bc_cache)

        full_m_k = full_ops.mass(k)
        full_m_kp1 = full_ops.mass(k + 1)
        kernel = retained_ops.harmonic_basis(k, 0)

        if system_type == "schur":
            retained_s_k = retained_ops.weak_laplacian(
                k,
                laplacian_method="inv_star",
                down_scale=down_scale,
                up_scale=up_scale,
            )
            gauge_sys = GaugeFixedSystem(retained_s_k, retained_ops.mass(k), kernel)
            affine_sys = AffineSchurGaugeFixedSystem(
                k=k,
                bc_sel=bc_sel,
                gauge_sys=gauge_sys,
                cbd_km1=full_ops.cbd(k - 1),
                cbd_km1_retained=retained_ops.cbd(k - 1),
                cbd_k=full_ops.cbd(k),
                mass_km1=full_ops.star(k - 1),
                mass_km1_retained=retained_ops.star(k - 1),
                mass_k=full_m_k,
                mass_kp1=full_m_kp1,
                down_scale=down_scale,
                up_scale=up_scale,
            )
        else:
            retained_s_k = retained_ops.weak_laplacian(
                k,
                laplacian_method="mixed",
                down_scale=down_scale,
                up_scale=up_scale,
            )
            gauge_sys = MixedGaugeFixedSystem(retained_s_k, kernel)
            affine_sys = AffineMixedGaugeFixedSystem(
                k=k,
                bc_sel=bc_sel,
                gauge_sys=gauge_sys,
                cbd_km1=full_ops.cbd(k - 1),
                cbd_k=full_ops.cbd(k),
                mass_km1=full_ops.mass(k - 1),
                mass_k=full_m_k,
                mass_kp1=full_m_kp1,
            )

        bc_data = HodgeBoundaryData(
            primary_essential_bd_coef=test_primary_essential,
            aux_essential_bd_coef=test_aux_essential,
            primary_natural_bd_load=primary_natural_bd_load,
            aux_natural_bd_load=aux_natural_bd_load,
        )
        affine_load = affine_sys.build_rhs(volume_load, bc_data)
        sol = SuperLU(affine_sys.lhs, backend="scipy")(affine_load.rhs)
        if system_type == "schur":
            primary_sol, _ = affine_sys.reconstruct_sol(sol, affine_load)
            return primary_sol
        else:
            primary_sol, aux_sol, _ = affine_sys.reconstruct_sol(sol, affine_load)
            return primary_sol, aux_sol

    assert torch.autograd.gradcheck(
        solve_fxn,
        (vert_coords, primary_essential_bd_coef, aux_essential_bd_coef),
        fast_mode=True,
        nondet_tol=1e-7,
    )


def test_affine_mixed_gauge_invariant_vert_coords_gradcheck(
    simple_sc_mesh: SimplicialMesh,
    simple_sc_disjoint_tris_bc: BoundarySelection,
    device,
):
    """
    Check AffineMixedGaugeFixedSystem grad through mesh coordinates with inhomogeneous BCs (b_1 = 1).

    With a detached harmonic kernel, autograd agrees with finite differences when
    the shifted primary load remains compatible (e.g., arbitrary primary essential
    BCs with zero auxiliary essential BCs and a compatible volume/natural load)
    and the outputs are gauge-invariant.
    """
    k = 1
    ch_dims = (2,)
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    base_mesh = simple_sc_mesh.to(dtype=torch.float64, device=device)
    vert_coords = (10.0 * base_mesh.vert_coords.clone()).requires_grad_()
    bc_sel = simple_sc_disjoint_tris_bc.to(device)

    n_constrained_1_splx = int(bc_sel.constrained_mask[k].sum().item())
    alpha = torch.randn(
        (bc_sel.n_retained_splx[0], *ch_dims), dtype=torch.float64, device=device
    )
    beta = torch.randn(
        (base_mesh.n_splx[2], *ch_dims), dtype=torch.float64, device=device
    )
    primary_essential_bd_coef = torch.randn(
        (n_constrained_1_splx, *ch_dims), dtype=torch.float64, device=device
    )
    aux_natural_bd_load = torch.randn(
        (base_mesh.n_splx[0], *ch_dims), dtype=torch.float64, device=device
    )
    gauge_constraint = torch.randn((1, *ch_dims), dtype=torch.float64, device=device)

    def gauge_inv_fxn(test_vert_coords):
        mesh = base_mesh.clone()
        mesh.vert_coords = test_vert_coords
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)

        full_ops = HodgeOperators(mesh, metric="consistent")
        retained_ops = full_ops.restrict(bc_cache)

        retained_s_1 = retained_ops.weak_laplacian(
            k, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
        )
        kernel = retained_ops.harmonic_basis(
            k,
            1,
            harmonic_method="dense",
            down_scale=down_scale,
            up_scale=up_scale,
            verify=False,
        )

        gauge_sys = MixedGaugeFixedSystem(retained_s_1, kernel)
        affine_sys = AffineMixedGaugeFixedSystem(
            k=k,
            bc_sel=bc_sel,
            gauge_sys=gauge_sys,
            cbd_km1=full_ops.cbd(k - 1),
            cbd_k=full_ops.cbd(k),
            mass_km1=full_ops.mass(k - 1),
            mass_k=full_ops.mass(k),
            mass_kp1=full_ops.mass(k + 1),
        )

        # Both volume_load (in im(M_1^Γ d_0^Γ)) and primary_natural_bd_load
        # (in im(d_1^T)) are orthogonal to the relative harmonic basis for all
        # mesh geometries, as is the primary essential lift shift -up_scale * d_1^T M_2 d_1 φ_g.
        volume_load = bc_sel.embed_retained(
            k, retained_ops.mass(k) @ (retained_ops.cbd(0) @ alpha)
        )
        primary_natural_bd_load = full_ops.cbd(k).T @ (full_ops.mass(k + 1) @ beta)
        bc_data = HodgeBoundaryData(
            primary_essential_bd_coef=primary_essential_bd_coef,
            primary_natural_bd_load=primary_natural_bd_load,
            aux_natural_bd_load=aux_natural_bd_load,
        )

        affine_load = affine_sys.build_rhs(
            volume_load, bc_data, gauge_constraint, incompatibility="raise"
        )
        sol = SuperLU(affine_sys.lhs, backend="scipy")(affine_load.rhs)
        primary_sol, aux_sol, _ = affine_sys.reconstruct_sol(sol, affine_load)

        d_sol = full_ops.cbd(k) @ primary_sol
        coexact_energy = 0.5 * torch.sum(d_sol * (full_ops.mass(k + 1) @ d_sol), dim=0)
        exact_energy = 0.5 * torch.sum(
            aux_sol * (full_ops.mass(k - 1) @ aux_sol), dim=0
        )

        return d_sol, aux_sol, coexact_energy, exact_energy

    assert torch.autograd.gradcheck(
        gauge_inv_fxn, (vert_coords,), fast_mode=True, nondet_tol=1e-7
    )
