import random

import pytest
import torch
from einops import einsum
from jaxtyping import Float
from torch import Tensor

from cochain.boundary import BoundaryRestrictionCache, BoundarySelection
from cochain.complex import SimplicialMesh
from cochain.hodge.gauge import GaugeFixedSystem, MixedGaugeFixedSystem
from cochain.hodge.laplacians import MixedWeakLaplacianBlocks
from cochain.sparse.decoupled_tensor import BaseDecoupledTensor
from cochain.sparse.linalg.solvers import SuperLU, splu

from ._hodge_utils import HodgeOperators


def _get_compatible_load(
    load: Float[Tensor, " k_splx *ch"],
    mass: Float[BaseDecoupledTensor, "k_splx k_splx"],
    kernel: Float[Tensor, "k_splx b_k"],
) -> Float[Tensor, " k_splx *ch"]:
    projector = mass @ kernel @ kernel.T
    kernel_proj = einsum(
        projector, load, "k_splx_i k_splx_j, k_splx_j ... -> k_splx_i ..."
    )
    return load - kernel_proj


def _min_m_norm_solve(
    a: Float[Tensor, "*b m n"],
    b: Float[Tensor, "*b m"] | Float[Tensor, "*b m k"],
    m: Float[Tensor, "*b n n"],
    rtol: float | None = None,
) -> Float[Tensor, "*b n"] | Float[Tensor, "*b n k"]:
    """
    Compute the minimum M-norm solution x to A @ x = b using the pseudoinverse.

    Note that the RHS b must be a compatible weak load.
    """
    # Ensure b has a trailing column dimension for matrix ops.
    is_1d_rhs = b.ndim == a.ndim - 1
    b_mat = b.unsqueeze(-1) if is_1d_rhs else b

    # Cholesky decomposition: M = L @ L.T, where L is lower triangular.
    l = torch.linalg.cholesky(m)
    # Form A_tilde = A @ inv(L.T) by solving X @ L.T = A.
    a_tilde = torch.linalg.solve_triangular(l.mT, a, upper=True, left=False)

    # Minimum Euclidean-norm solution in y-space via pseudoinverse.
    y = torch.linalg.pinv(a_tilde, rtol=rtol) @ b_mat
    # Transform back: solve L.T @ x = y.
    x = torch.linalg.solve_triangular(l.mT, y, upper=True, left=True)

    return x.squeeze(-1) if is_1d_rhs else x


@pytest.mark.parametrize(
    "mesh, bettis",
    [
        ("icosphere_mesh", [1, 0, 1]),
        ("two_tris_mesh", [1, 0, 0]),
        ("two_disjoint_tris_mesh", [2, 0, 0]),
        ("flat_annulus_mesh", [1, 1, 0]),
        ("two_tets_mesh", [1, 0, 0, 0]),
        ("solid_torus_mesh", [1, 1, 0, 0]),
        ("solid_spherical_shell_mesh", [1, 0, 1, 0]),
    ],
)
@pytest.mark.parametrize("primary_load_type", ["compatible", "incompatible", "zero"])
@pytest.mark.parametrize("gauge_constraint_is_zero", [True, False])
def test_gauge_fixed_system(
    mesh, bettis, primary_load_type, gauge_constraint_is_zero, request, device
):
    mesh: SimplicialMesh = request.getfixturevalue(mesh).to(
        dtype=torch.float64, device=device
    )

    # When both the primary_load and gauge_constraint is None,
    # the channel dims cannot be inferred and is assumed to be trivial.
    if (primary_load_type == "zero") and gauge_constraint_is_zero:
        ch_dims = tuple()
    else:
        ch_dims = (3,)

    ops = HodgeOperators(mesh, metric="barycentric" if mesh.dim == 2 else "consistent")

    for k, betti in enumerate(bettis):
        if (primary_load_type == "incompatible") and (betti == 0):
            continue

        s_k = ops.weak_laplacian(k, laplacian_method="inv_star")
        m_k = ops.mass(k)

        s_k_dense = s_k.to_dense()
        m_k_dense = m_k.to_dense()
        n_k_splx = ops.n_splx(k)

        kernel = ops.harmonic_basis(k, betti, op=s_k)

        gauge_sys = GaugeFixedSystem(s_k, m_k, kernel)
        solver = SuperLU(gauge_sys.lhs, backend="scipy")

        # Whether the primary weak load is compatible affects the Lagrange multiplier.
        # Whether the gauge constraint target is zero affects whether the primary
        # deg-k solution has a component in the kernel.
        match primary_load_type:
            case "compatible":
                weak_load = _get_compatible_load(
                    load=torch.randn(
                        (n_k_splx, *ch_dims), dtype=m_k.dtype, device=m_k.device
                    ),
                    mass=m_k,
                    kernel=kernel,
                )
                min_norm_sol = _min_m_norm_solve(a=s_k_dense, b=weak_load, m=m_k_dense)
                lagrange_mult_true = s_k_dense.new_zeros((betti, *ch_dims))

            case "incompatible":
                compatible_load = _get_compatible_load(
                    load=torch.randn(
                        (n_k_splx, *ch_dims), dtype=m_k.dtype, device=m_k.device
                    ),
                    mass=m_k,
                    kernel=kernel,
                )
                # The incompatible weak load component lives in span(M_k@H).
                incompatible_load = m_k @ kernel[:, [0]]

                weak_load = compatible_load + incompatible_load
                min_norm_sol = _min_m_norm_solve(
                    a=s_k_dense, b=compatible_load, m=m_k_dense
                )
                lagrange_mult_true = kernel.T @ weak_load

            case "zero":
                weak_load = None
                min_norm_sol = s_k_dense.new_zeros((n_k_splx, *ch_dims))
                lagrange_mult_true = s_k_dense.new_zeros((betti, *ch_dims))

        if gauge_constraint_is_zero:
            gauge_constraint = None
            primary_sol_true = min_norm_sol
        else:
            # When the kernel is trivial, the gauge_constraint should be
            # ignored automatically.
            gauge_constraint = torch.randn(
                (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
            )
            null_component = kernel @ gauge_constraint
            primary_sol_true = min_norm_sol + null_component

        rhs, compatibility = gauge_sys.build_rhs(
            weak_load, gauge_constraint, incompatibility="project"
        )
        assert compatibility.all_compatible.item() == (
            primary_load_type in ["compatible", "zero"]
        )

        sol = solver(rhs)
        primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

        torch.testing.assert_close(primary_sol, primary_sol_true)
        torch.testing.assert_close(lagrange_mult, lagrange_mult_true)


@pytest.mark.parametrize("primary_load_type", ["compatible", "incompatible", "zero"])
@pytest.mark.parametrize("gauge_constraint_is_zero", [True, False])
def test_gauge_fixed_system_with_rel_bcs(
    simple_sc_mesh: SimplicialMesh,
    simple_sc_disjoint_tris_bc: BoundarySelection,
    primary_load_type,
    gauge_constraint_is_zero,
    device,
):
    mesh = simple_sc_mesh.to(dtype=torch.float64, device=device)
    rel_bettis = [0, 1, 0, 0]

    # When both the primary_load and gauge_constraint is None,
    # the channel dims cannot be inferred and is assumed to be trivial.
    if (primary_load_type == "zero") and gauge_constraint_is_zero:
        ch_dims = tuple()
    else:
        ch_dims = (3,)

    bc_sel = simple_sc_disjoint_tris_bc.to(device)
    bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)
    ops = HodgeOperators(mesh, bc_cache=bc_cache)

    for k, betti in enumerate(rel_bettis):
        if (primary_load_type == "incompatible") and (betti == 0):
            continue

        s_k = ops.weak_laplacian(k, laplacian_method="inv_star")
        m_k = ops.mass(k)

        s_k_dense = s_k.to_dense()
        m_k_dense = m_k.to_dense()
        n_k_splx = ops.n_splx(k)

        kernel = ops.harmonic_basis(k, betti, op=s_k)

        gauge_sys = GaugeFixedSystem(s_k, m_k, kernel)
        solver = SuperLU(gauge_sys.lhs, backend="scipy")

        # Whether the primary weak load is compatible affects the Lagrange multiplier.
        # Whether the gauge constraint target is zero affects whether the primary
        # deg-k solution has a component in the kernel.
        match primary_load_type:
            case "compatible":
                weak_load = _get_compatible_load(
                    load=torch.randn(
                        (n_k_splx, *ch_dims), dtype=m_k.dtype, device=m_k.device
                    ),
                    mass=m_k,
                    kernel=kernel,
                )
                min_norm_sol = _min_m_norm_solve(a=s_k_dense, b=weak_load, m=m_k_dense)
                lagrange_mult_true = s_k_dense.new_zeros((betti, *ch_dims))

            case "incompatible":
                compatible_load = _get_compatible_load(
                    load=torch.randn(
                        (n_k_splx, *ch_dims), dtype=m_k.dtype, device=m_k.device
                    ),
                    mass=m_k,
                    kernel=kernel,
                )
                # The incompatible weak load component lives in span(M_k@H).
                incompatible_load = m_k @ kernel[:, [0]]

                weak_load = compatible_load + incompatible_load
                min_norm_sol = _min_m_norm_solve(
                    a=s_k_dense, b=compatible_load, m=m_k_dense
                )
                lagrange_mult_true = kernel.T @ weak_load

            case "zero":
                weak_load = None
                min_norm_sol = s_k_dense.new_zeros((n_k_splx, *ch_dims))
                lagrange_mult_true = s_k_dense.new_zeros((betti, *ch_dims))

        if gauge_constraint_is_zero:
            gauge_constraint = None
            primary_sol_true = min_norm_sol
        else:
            # When the kernel is trivial, the gauge_constraint should be
            # ignored automatically.
            gauge_constraint = torch.randn(
                (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
            )
            null_component = kernel @ gauge_constraint
            primary_sol_true = min_norm_sol + null_component

        rhs, compatibility = gauge_sys.build_rhs(
            weak_load, gauge_constraint, incompatibility="project"
        )
        assert compatibility.all_compatible.item() == (
            primary_load_type in ["compatible", "zero"]
        )

        sol = solver(rhs)
        primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

        torch.testing.assert_close(primary_sol, primary_sol_true)
        torch.testing.assert_close(lagrange_mult, lagrange_mult_true)


@pytest.mark.parametrize(
    "mesh, b_1",
    [
        ("two_tris_mesh", 0),
        ("flat_annulus_mesh", 1),
        ("two_tets_mesh", 0),
        ("solid_torus_mesh", 1),
    ],
)
@pytest.mark.parametrize("sublaplacian_type", ["up", "down"])
def test_gauge_fixed_sublaplacian_system(mesh, b_1, sublaplacian_type, request, device):
    mesh: SimplicialMesh = request.getfixturevalue(mesh).to(
        dtype=torch.float64, device=device
    )

    scale = 2.0
    ch_dims = (3,)

    ops = HodgeOperators(mesh, metric="barycentric" if mesh.dim == 2 else "consistent")
    m_1 = ops.mass(1)

    match sublaplacian_type:
        case "down":
            s_1 = ops.weak_laplacian(1, laplacian_method="inv_star", up_scale=scale)
            s_1_sub = ops.weak_down_laplacian(1, down_method="inv_star")
        case "up":
            s_1 = ops.weak_laplacian(1, laplacian_method="inv_star", down_scale=scale)
            s_1_sub = ops.weak_up_laplacian(1)
        case _:
            raise ValueError()

    full_kernel = ops.harmonic_basis(1, b_1, op=s_1)

    gauge_sys = GaugeFixedSystem(s_1, m_1, full_kernel)
    solver = SuperLU(gauge_sys.lhs, backend="scipy")

    # A simple way to get a weak primary load orthogonal to ker(S_sub) is to use
    # a vector in im(S_sub).
    weak_load = s_1_sub @ torch.randn(
        (mesh.n_splx[1], *ch_dims), dtype=m_1.dtype, device=m_1.device
    )
    primary_sol_true = _min_m_norm_solve(
        a=s_1_sub.to_dense(), b=weak_load, m=m_1.to_dense()
    )

    rhs, _ = gauge_sys.build_rhs(weak_load, None, incompatibility="project")

    sol = solver(rhs)
    primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

    torch.testing.assert_close(primary_sol, primary_sol_true)
    torch.testing.assert_close(lagrange_mult, torch.zeros_like(lagrange_mult))


@pytest.mark.parametrize(
    "mesh, bettis",
    [
        ("two_tets_mesh", [0, 0, 0]),
        ("solid_spherical_shell_mesh", [0, 1, 0]),
    ],
)
@pytest.mark.parametrize("primary_load_type", ["compatible", "incompatible", "zero"])
@pytest.mark.parametrize("aux_load_is_zero", [True, False])
@pytest.mark.parametrize("gauge_constraint_is_zero", [True, False])
def test_mixed_gauge_fixed_system(
    mesh,
    bettis,
    primary_load_type,
    aux_load_is_zero,
    gauge_constraint_is_zero,
    request,
    device,
):
    if (primary_load_type == "incompatible") and all(b == 0 for b in bettis):
        pytest.skip()

    mesh: SimplicialMesh = request.getfixturevalue(mesh).to(
        dtype=torch.float64, device=device
    )

    # When primary_load, aux_load, and gauge_constraint are all None,
    # the channel dims cannot be inferred and are assumed to be trivial.
    if (primary_load_type == "zero") and aux_load_is_zero and gauge_constraint_is_zero:
        ch_dims = tuple()
    else:
        ch_dims = (3,)

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    ops = HodgeOperators(mesh)

    # Consider the weak 1-, 2-, and 3-Laplacians.
    for k, betti in enumerate(bettis, start=1):
        if (primary_load_type == "incompatible") and (betti == 0):
            continue

        s_k_blocks: MixedWeakLaplacianBlocks = ops.weak_laplacian(
            k, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
        )
        mass_km1_solver = SuperLU(s_k_blocks.mass_km1, backend="scipy")

        # Form the dense primal Schur-complement weak k-Laplacian S_k for GEP
        # and minimum-M_k-norm reference solves.
        s_k_dense = ops.weak_laplacian(
            k, laplacian_method="solver", down_scale=down_scale, up_scale=up_scale
        )
        m_k_dense = s_k_blocks.mass_k.to_dense()

        n_km1_splx = ops.n_splx(k - 1)
        n_k_splx = ops.n_splx(k)

        kernel = ops.harmonic_basis(k, betti, op=s_k_dense)

        gauge_sys = MixedGaugeFixedSystem(s_k_blocks, kernel)
        gauge_sys_solver = SuperLU(gauge_sys.lhs, backend="scipy")

        # Whether the primary weak load is compatible affects the Lagrange multiplier.
        # Whether the auxiliary weak load is zero affects the codiff relation.
        # Whether the gauge constraint target is zero affects whether the primary
        # deg-k solution has a component in the kernel.
        match primary_load_type:
            case "compatible":
                weak_primary_load = _get_compatible_load(
                    load=torch.randn(
                        (n_k_splx, *ch_dims),
                        dtype=m_k_dense.dtype,
                        device=m_k_dense.device,
                    ),
                    mass=m_k_dense,
                    kernel=kernel,
                )
                compatible_primary_load = weak_primary_load
                lagrange_mult_true = s_k_dense.new_zeros((betti, *ch_dims))

            case "incompatible":
                compatible_primary_load = _get_compatible_load(
                    load=torch.randn(
                        (n_k_splx, *ch_dims),
                        dtype=m_k_dense.dtype,
                        device=m_k_dense.device,
                    ),
                    mass=m_k_dense,
                    kernel=kernel,
                )
                # The incompatible weak load component lives in span(M_k@H).
                incompatible_load = m_k_dense @ kernel[:, [0]]

                weak_primary_load = compatible_primary_load + incompatible_load
                lagrange_mult_true = kernel.T @ weak_primary_load

            case "zero":
                weak_primary_load = None
                compatible_primary_load = s_k_dense.new_zeros((n_k_splx, *ch_dims))
                lagrange_mult_true = s_k_dense.new_zeros((betti, *ch_dims))

        # When the weak auxiliary load is not zero, it effectively shifts the
        # Schur-complement primary RHS as
        #
        # r_k -> r_k + τ_down * M_k @ d_{k-1} @ inv(M_{k-1}) @ r_{k-1}
        #
        # This shifted RHS can be used in combination with the dense Schur-complement
        # S_k to determine the minimum-M_k-norm using _min_m_norm_solve(). Note
        # that the shift is always orthogonal to H (since all harmonic forms are
        # co-closed d_{k-1}.T@M_kH =0) and thus does not affect the compatibility
        # of the (shifted) weak primary load.
        if aux_load_is_zero:
            weak_aux_load = None
            shifted_primary_load = compatible_primary_load
        else:
            weak_aux_load = torch.randn(
                (n_km1_splx, *ch_dims), dtype=m_k_dense.dtype, device=m_k_dense.device
            )
            shifted_primary_load = compatible_primary_load + down_scale * (
                s_k_blocks.mass_k
                @ (s_k_blocks.cbd_km1 @ mass_km1_solver(weak_aux_load))
            )

        min_norm_primary_sol = _min_m_norm_solve(
            a=s_k_dense, b=shifted_primary_load, m=m_k_dense
        )

        if gauge_constraint_is_zero:
            gauge_constraint = None
            primary_sol_true = min_norm_primary_sol
        else:
            # When the kernel is trivial, the gauge_constraint should be
            # ignored automatically.
            gauge_constraint = torch.randn(
                (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
            )
            null_component = kernel @ gauge_constraint
            primary_sol_true = min_norm_primary_sol + null_component

        # When the weak auxiliary load is not zero, the shifted codiff relation
        # between the primary and auxiliary solutions is y = δ_k@x - inv(M_{k-1})@r_{k-1},
        # or y = inv(M_{k-1}) @ (d_{k-1}.T @ M_k @ x - r_{k-1})
        codiff_rhs = s_k_blocks.cbd_km1.T @ (s_k_blocks.mass_k @ primary_sol_true)
        if weak_aux_load is not None:
            codiff_rhs = codiff_rhs - weak_aux_load
        aux_sol_true = mass_km1_solver(codiff_rhs)

        rhs, compatibility = gauge_sys.build_rhs(
            weak_primary_load,
            weak_aux_load,
            gauge_constraint,
            incompatibility="project",
        )
        assert compatibility.all_compatible.item() == (
            primary_load_type in ["compatible", "zero"]
        )

        sol = gauge_sys_solver(rhs)
        primary_sol, aux_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

        torch.testing.assert_close(primary_sol, primary_sol_true)
        torch.testing.assert_close(aux_sol, aux_sol_true)
        torch.testing.assert_close(lagrange_mult, lagrange_mult_true)


@pytest.mark.parametrize("primary_load_type", ["compatible", "incompatible", "zero"])
@pytest.mark.parametrize("aux_load_is_zero", [True, False])
@pytest.mark.parametrize("gauge_constraint_is_zero", [True, False])
def test_mixed_gauge_fixed_system_with_rel_bc(
    simple_sc_mesh: SimplicialMesh,
    simple_sc_disjoint_tris_bc: BoundarySelection,
    primary_load_type,
    aux_load_is_zero,
    gauge_constraint_is_zero,
    device,
):
    mesh = simple_sc_mesh.to(dtype=torch.float64, device=device)
    rel_bettis = [1, 0]

    # When primary_load, aux_load, and gauge_constraint are all None,
    # the channel dims cannot be inferred and are assumed to be trivial.
    if (primary_load_type == "zero") and aux_load_is_zero and gauge_constraint_is_zero:
        ch_dims = tuple()
    else:
        ch_dims = (3,)

    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    bc_sel = simple_sc_disjoint_tris_bc.to(device)
    bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)
    ops = HodgeOperators(mesh, bc_cache=bc_cache)

    # Only consider the weak 1- and 2-Laplacians.
    for k, betti in enumerate(rel_bettis, start=1):
        if (primary_load_type == "incompatible") and (betti == 0):
            continue

        s_k_blocks: MixedWeakLaplacianBlocks = ops.weak_laplacian(
            k, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
        )
        mass_km1_solver = SuperLU(s_k_blocks.mass_km1, backend="scipy")

        # Form the dense primal Schur-complement weak k-Laplacian S_k for GEP
        # and minimum-M_k-norm reference solves.
        s_k_dense = ops.weak_laplacian(
            k, laplacian_method="dense", down_scale=down_scale, up_scale=up_scale
        )
        m_k_dense = s_k_blocks.mass_k.to_dense()

        n_km1_splx = ops.n_splx(k - 1)
        n_k_splx = ops.n_splx(k)

        kernel = ops.harmonic_basis(k, betti, op=s_k_dense)

        gauge_sys = MixedGaugeFixedSystem(s_k_blocks, kernel)
        gauge_sys_solver = SuperLU(gauge_sys.lhs, backend="scipy")

        match primary_load_type:
            case "compatible":
                weak_primary_load = _get_compatible_load(
                    load=torch.randn(
                        (n_k_splx, *ch_dims),
                        dtype=m_k_dense.dtype,
                        device=m_k_dense.device,
                    ),
                    mass=m_k_dense,
                    kernel=kernel,
                )
                compatible_primary_load = weak_primary_load
                lagrange_mult_true = s_k_dense.new_zeros((betti, *ch_dims))

            case "incompatible":
                compatible_primary_load = _get_compatible_load(
                    load=torch.randn(
                        (n_k_splx, *ch_dims),
                        dtype=m_k_dense.dtype,
                        device=m_k_dense.device,
                    ),
                    mass=m_k_dense,
                    kernel=kernel,
                )
                # The incompatible weak load component lives in span(M_k@H).
                incompatible_load = m_k_dense @ kernel[:, [0]]

                weak_primary_load = compatible_primary_load + incompatible_load
                lagrange_mult_true = kernel.T @ weak_primary_load

            case "zero":
                weak_primary_load = None
                compatible_primary_load = s_k_dense.new_zeros((n_k_splx, *ch_dims))
                lagrange_mult_true = s_k_dense.new_zeros((betti, *ch_dims))

        if aux_load_is_zero:
            weak_aux_load = None
            shifted_primary_load = compatible_primary_load
        else:
            weak_aux_load = torch.randn(
                (n_km1_splx, *ch_dims), dtype=m_k_dense.dtype, device=m_k_dense.device
            )
            shifted_primary_load = compatible_primary_load + down_scale * (
                s_k_blocks.mass_k
                @ (s_k_blocks.cbd_km1 @ mass_km1_solver(weak_aux_load))
            )

        min_norm_primary_sol = _min_m_norm_solve(
            a=s_k_dense, b=shifted_primary_load, m=m_k_dense
        )

        if gauge_constraint_is_zero:
            gauge_constraint = None
            primary_sol_true = min_norm_primary_sol
        else:
            # When the kernel is trivial, the gauge_constraint should be
            # ignored automatically.
            gauge_constraint = torch.randn(
                (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
            )
            null_component = kernel @ gauge_constraint
            primary_sol_true = min_norm_primary_sol + null_component

        codiff_rhs = s_k_blocks.cbd_km1.T @ (s_k_blocks.mass_k @ primary_sol_true)
        if weak_aux_load is not None:
            codiff_rhs = codiff_rhs - weak_aux_load
        aux_sol_true = mass_km1_solver(codiff_rhs)

        rhs, compatibility = gauge_sys.build_rhs(
            weak_primary_load,
            weak_aux_load,
            gauge_constraint,
            incompatibility="project",
        )
        assert compatibility.all_compatible.item() == (
            primary_load_type in ["compatible", "zero"]
        )

        sol = gauge_sys_solver(rhs)
        primary_sol, aux_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

        torch.testing.assert_close(primary_sol, primary_sol_true)
        torch.testing.assert_close(aux_sol, aux_sol_true)
        torch.testing.assert_close(lagrange_mult, lagrange_mult_true)


@pytest.mark.parametrize(
    "mesh, b_2",
    [
        ("two_tets_mesh", 0),
        ("solid_spherical_shell_mesh", 1),
    ],
)
def test_mixed_gauge_fixed_sublaplacian_system(
    mesh,
    b_2,
    request,
    device,
):
    mesh: SimplicialMesh = request.getfixturevalue(mesh).to(
        dtype=torch.float64, device=device
    )

    scale = 2.0
    ch_dims = (3,)

    ops = HodgeOperators(mesh)
    s_2_blocks = ops.weak_laplacian(2, laplacian_method="mixed", up_scale=scale)
    s_2_dense = ops.weak_laplacian(2, laplacian_method="solver", up_scale=scale)

    s_2_down_blocks = ops.weak_down_laplacian(2, down_method="mixed")
    s_2_down_dense = ops.weak_down_laplacian(2, down_method="solver")

    mass_1_solver = SuperLU(s_2_blocks.mass_km1, backend="scipy")
    m_2_dense = s_2_blocks.mass_k.to_dense()

    full_kernel = ops.harmonic_basis(2, b_2, op=s_2_dense)

    gauge_sys = MixedGaugeFixedSystem(s_2_blocks, full_kernel)
    gauge_sys_solver = SuperLU(gauge_sys.lhs, backend="scipy")

    primary_cochain = torch.randn(
        (mesh.n_splx[2], *ch_dims),
        dtype=m_2_dense.dtype,
        device=m_2_dense.device,
    )
    aux_cochain = splu(
        s_2_down_blocks.mass_km1,
        s_2_down_blocks.build_codiff_rhs(primary_cochain),
        backend="scipy",
    )
    weak_primary_load = s_2_down_blocks.matvec_with_codiff(primary_cochain, aux_cochain)

    primary_sol_true = _min_m_norm_solve(
        a=s_2_down_dense, b=weak_primary_load, m=m_2_dense
    )

    codiff_rhs = s_2_blocks.cbd_km1.T @ (s_2_blocks.mass_k @ primary_sol_true)
    aux_sol_true = mass_1_solver(codiff_rhs)

    rhs, _ = gauge_sys.build_rhs(
        weak_primary_load,
        None,
        None,
        incompatibility="project",
    )

    sol = gauge_sys_solver(rhs)
    primary_sol, aux_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

    torch.testing.assert_close(primary_sol, primary_sol_true)
    torch.testing.assert_close(aux_sol, aux_sol_true)
    torch.testing.assert_close(lagrange_mult, torch.zeros_like(lagrange_mult))


def test_gauge_incompatibility_policies_and_validation(
    solid_spherical_shell_mesh: SimplicialMesh, device
):
    ops = HodgeOperators(
        solid_spherical_shell_mesh.to(dtype=torch.float64, device=device)
    )

    s_2_sparse = ops.weak_laplacian(2, laplacian_method="inv_star")
    s_2_blocks = ops.weak_laplacian(2, laplacian_method="mixed")
    s_2_dense = ops.weak_laplacian(2, laplacian_method="dense")

    m_2_sparse = ops.mass(2)
    kernel = ops.harmonic_basis(2, 1, op=s_2_dense)

    # Kernel shape validation.
    with pytest.raises(ValueError, match="Inconsistent 'kernel' shape"):
        GaugeFixedSystem(s_2_sparse, m_2_sparse, kernel.squeeze(-1))
    with pytest.raises(ValueError, match="Inconsistent 'kernel' shape"):
        GaugeFixedSystem(s_2_sparse, m_2_sparse, kernel[:-1])
    with pytest.raises(ValueError, match="Inconsistent 'kernel' shape"):
        MixedGaugeFixedSystem(s_2_blocks, kernel.squeeze(-1))
    with pytest.raises(ValueError, match="Inconsistent 'kernel' shape"):
        MixedGaugeFixedSystem(s_2_blocks, kernel[:-1])

    # Incompatibility policy handling.
    gauge_sys = MixedGaugeFixedSystem(s_2_blocks, kernel)
    incompatible_load = m_2_sparse @ kernel

    with pytest.raises(ValueError, match="Unknown 'incompatibility' argument"):
        gauge_sys.build_rhs(incompatible_load, incompatibility="invalid")

    with pytest.raises(ValueError, match="inconsistent"):
        gauge_sys.build_rhs(incompatible_load, incompatibility="raise")

    with pytest.warns(UserWarning, match="inconsistent"):
        _, compatibility = gauge_sys.build_rhs(
            incompatible_load, incompatibility="warn"
        )

    assert not compatibility.all_compatible.item()


@pytest.mark.parametrize(
    "mesh, k, b_k",
    [
        ("two_tris_mesh", 1, 0),
        ("flat_annulus_mesh", 1, 1),
        ("two_disjoint_tris_mesh", 0, 2),
    ],
)
def test_gauge_fixed_system_rhs_gradcheck(mesh, k, b_k, request, device):
    """Check the GaugeFixedSystem grad through the rhs tensor."""
    mesh: SimplicialMesh = request.getfixturevalue(mesh).to(
        dtype=torch.float64, device=device
    )
    ch_dims = (2,)

    ops = HodgeOperators(mesh, metric="barycentric")
    s_k = ops.weak_laplacian(k, laplacian_method="inv_star")
    m_k = ops.mass(k)
    n_k_splx = ops.n_splx(k)
    kernel = ops.harmonic_basis(k, b_k, op=s_k)

    gauge_sys = GaugeFixedSystem(s_k, m_k, kernel)
    solver = SuperLU(gauge_sys.lhs, backend="scipy")

    if b_k == 0:
        primary_load = torch.randn(
            (n_k_splx, *ch_dims),
            dtype=m_k.dtype,
            device=m_k.device,
            requires_grad=True,
        )

        def rhs_fxn(test_primary_load):
            rhs, _ = gauge_sys.build_rhs(test_primary_load)
            sol = solver(rhs)
            primary_sol, _ = gauge_sys.unpack_sol(sol)
            return primary_sol

        assert torch.autograd.gradcheck(rhs_fxn, (primary_load,), fast_mode=True)

    else:
        # Ensure a strictly positive incompatible component in every channel so
        # compatibility.norm is smooth at the evaluation point.
        base_load = _get_compatible_load(
            torch.randn((n_k_splx, *ch_dims), dtype=m_k.dtype, device=m_k.device),
            mass=m_k,
            kernel=kernel,
        )
        incompat_shift = 2.0 * (m_k @ kernel[:, [0]]).expand(-1, *ch_dims)
        primary_load = (base_load + incompat_shift).detach().clone().requires_grad_()
        gauge_constraint = torch.randn(
            (b_k, *ch_dims),
            dtype=m_k.dtype,
            device=m_k.device,
            requires_grad=True,
        )

        def rhs_fxn(test_primary_load, test_gauge_constraint):
            rhs, compatibility = gauge_sys.build_rhs(
                test_primary_load,
                test_gauge_constraint,
                incompatibility="project",
            )
            sol = solver(rhs)
            primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)
            return (
                primary_sol,
                lagrange_mult,
                compatibility.kernel_proj,
                compatibility.norm,
            )

        assert torch.autograd.gradcheck(
            rhs_fxn, (primary_load, gauge_constraint), fast_mode=True
        )


def test_mixed_gauge_fixed_system_rhs_gradcheck_with_two_tets_mesh(
    two_tets_mesh: SimplicialMesh, device
):
    """Check the MixedGaugeFixedSystem grad through the rhs tensor (b_k = 0)."""
    ch_dims = (2,)
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mesh = two_tets_mesh.to(dtype=torch.float64, device=device)
    ops = HodgeOperators(mesh)
    s_2_blocks: MixedWeakLaplacianBlocks = ops.weak_laplacian(
        2, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
    )
    # b_2 is zero for this mesh.
    kernel = ops.harmonic_basis(2, 0)

    gauge_sys = MixedGaugeFixedSystem(s_2_blocks, kernel)
    solver = SuperLU(gauge_sys.lhs, backend="scipy")

    primary_load = torch.randn(
        (mesh.n_splx[2], *ch_dims),
        dtype=mesh.dtype,
        device=mesh.device,
        requires_grad=True,
    )
    aux_load = torch.randn(
        (mesh.n_splx[1], *ch_dims),
        dtype=mesh.dtype,
        device=mesh.device,
        requires_grad=True,
    )

    def rhs_fxn(test_primary_load, test_aux_load):
        rhs, _ = gauge_sys.build_rhs(test_primary_load, test_aux_load)
        sol = solver(rhs)
        primary_sol, aux_sol, _ = gauge_sys.unpack_sol(sol)
        return primary_sol, aux_sol

    assert torch.autograd.gradcheck(rhs_fxn, (primary_load, aux_load), fast_mode=True)


def test_mixed_gauge_fixed_system_rhs_gradcheck_with_simple_sc_mesh(
    simple_sc_mesh: SimplicialMesh,
    simple_sc_disjoint_tris_bc: BoundarySelection,
    device,
):
    """Check the MixedGaugeFixedSystem grad through the rhs tensor (b_k = 1)."""
    ch_dims = (2,)
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    mesh = simple_sc_mesh.to(dtype=torch.float64, device=device)
    bc_sel = simple_sc_disjoint_tris_bc.to(device)
    bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)
    ops = HodgeOperators(mesh, bc_cache=bc_cache)

    s_1_blocks = ops.weak_laplacian(
        1, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
    )
    m_1 = ops.mass(1)
    # b_1 is 1 for this mesh.
    kernel = ops.harmonic_basis(
        1, 1, harmonic_method="dense", down_scale=down_scale, up_scale=up_scale
    )

    gauge_sys = MixedGaugeFixedSystem(s_1_blocks, kernel)
    solver = SuperLU(gauge_sys.lhs, backend="scipy")

    base_load = _get_compatible_load(
        torch.randn(
            (ops.n_splx(1), *ch_dims),
            dtype=mesh.dtype,
            device=mesh.device,
        ),
        mass=m_1,
        kernel=kernel,
    )
    incompat_shift = 2.0 * (m_1 @ kernel[:, [0]]).expand(-1, *ch_dims)
    primary_load = (base_load + incompat_shift).detach().clone().requires_grad_()
    aux_load = torch.randn(
        (ops.n_splx(0), *ch_dims),
        dtype=mesh.dtype,
        device=mesh.device,
        requires_grad=True,
    )
    gauge_constraint = torch.randn(
        (1, *ch_dims),
        dtype=mesh.dtype,
        device=mesh.device,
        requires_grad=True,
    )

    def rhs_fxn(test_primary_load, test_aux_load, test_gauge_constraint):
        rhs, compatibility = gauge_sys.build_rhs(
            test_primary_load,
            test_aux_load,
            test_gauge_constraint,
            incompatibility="project",
        )
        sol = solver(rhs)
        primary_sol, aux_sol, lagrange_mult = gauge_sys.unpack_sol(sol)
        return (
            primary_sol,
            aux_sol,
            lagrange_mult,
            compatibility.kernel_proj,
            compatibility.norm,
        )

    assert torch.autograd.gradcheck(
        rhs_fxn, (primary_load, aux_load, gauge_constraint), fast_mode=True
    )


@pytest.mark.parametrize("mesh", ["two_tris_mesh", "two_tets_mesh"])
def test_gauge_fixed_system_load_and_vert_coords_gradcheck(mesh, request, device):
    """Check the GaugeFixedSystem grad through the mesh coordinates and primary load (b_k = 0)."""
    base_mesh: SimplicialMesh = request.getfixturevalue(mesh).to(
        dtype=torch.float64, device=device
    )
    vert_coords = (10.0 * base_mesh.vert_coords.clone()).requires_grad_()

    n_1_splx = base_mesh.n_splx[1]
    ch_dims = (2,)

    primary_load = torch.randn(
        (n_1_splx, *ch_dims),
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )

    def solve_fxn(test_vert_coords, test_primary_load):
        mesh = base_mesh.clone()
        mesh.vert_coords = test_vert_coords

        ops = HodgeOperators(
            mesh, metric="barycentric" if mesh.dim == 2 else "consistent"
        )
        s_1 = ops.weak_laplacian(1, laplacian_method="inv_star")
        gauge_sys = GaugeFixedSystem(s_1, ops.mass(1), ops.harmonic_basis(1, 0))

        rhs, _ = gauge_sys.build_rhs(test_primary_load)
        # Use stateful SuperLU so the factorized solver survives multiple backward
        # evaluations inside gradcheck.
        sol = SuperLU(gauge_sys.lhs, backend="scipy")(rhs)
        primary_sol, _ = gauge_sys.unpack_sol(sol)

        return primary_sol

    assert torch.autograd.gradcheck(
        solve_fxn,
        (vert_coords, primary_load),
        fast_mode=True,
        nondet_tol=1e-7,
    )


def test_mixed_gauge_fixed_system_load_and_vert_coords_gradcheck(
    simple_sc_mesh: SimplicialMesh,
    simple_sc_disjoint_tris_bc: BoundarySelection,
    device,
):
    """Check the MixedGaugeFixedSystem grad through the mesh coordinates and primary load (b_k = 0)."""
    base_mesh = simple_sc_mesh.to(dtype=torch.float64, device=device).clone()
    vert_coords = (10.0 * base_mesh.vert_coords.clone()).requires_grad_()
    bc_sel = simple_sc_disjoint_tris_bc.to(device)

    ch_dims = (2,)
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    primary_load = torch.randn(
        (bc_sel.n_retained_splx[2], *ch_dims),
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    aux_load = torch.randn(
        (bc_sel.n_retained_splx[1], *ch_dims),
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )

    def solve_fxn(test_vert_coords, test_primary_load, test_aux_load):
        mesh = base_mesh.clone()
        mesh.vert_coords = test_vert_coords
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)
        ops = HodgeOperators(mesh, bc_cache=bc_cache)

        s_2_blocks = ops.weak_laplacian(
            2, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
        )
        gauge_sys = MixedGaugeFixedSystem(s_2_blocks, ops.harmonic_basis(2, 0))

        rhs, _ = gauge_sys.build_rhs(test_primary_load, test_aux_load)
        sol = SuperLU(gauge_sys.lhs, backend="scipy")(rhs)
        primary_sol, aux_sol, _ = gauge_sys.unpack_sol(sol)

        return primary_sol, aux_sol

    assert torch.autograd.gradcheck(
        solve_fxn,
        (vert_coords, primary_load, aux_load),
        fast_mode=True,
        nondet_tol=1e-7,
    )


def test_gauge_fixed_system_gauge_invariant_vert_coords_gradcheck(
    flat_annulus_mesh: SimplicialMesh, device
):
    """
    Check the GaugeFixedSystem grad through the mesh coordinates (b_k > 0).

    This test is setup to stop gradient through the kernel; as such, the autograd
    gradient agrees with the finite-difference gradient only when the primary load
    is compatible and the loss function is gauge-invariant (e.g., exact and co-exact
    energies).
    """
    base_mesh = flat_annulus_mesh.to(dtype=torch.float64, device=device)
    vert_coords = (10.0 * base_mesh.vert_coords.clone()).requires_grad_()

    ch_dims = (2,)
    alpha = torch.randn(
        (base_mesh.n_splx[0], *ch_dims), dtype=torch.float64, device=device
    )
    beta = torch.randn(
        (base_mesh.n_splx[2], *ch_dims), dtype=torch.float64, device=device
    )

    def gauge_inv_fxn(test_vert_coords):
        mesh = base_mesh.clone()
        mesh.vert_coords = test_vert_coords

        ops = HodgeOperators(mesh, metric="barycentric")
        s_1 = ops.weak_laplacian(1, laplacian_method="inv_star")
        kernel = ops.harmonic_basis(1, 1, op=s_1, verify=False)

        gauge_sys = GaugeFixedSystem(s_1, ops.mass(1), kernel)

        # Construct a weak primary load as the sum of two random vectors drawn
        # from im(d_k.T) and im(M_k@d_{k-1}), which is guaranteed by the Hodge
        # decomposition to be in im(S_k) and thus compatible with the linear system.
        # This is an alternative to sampling from the column space of S_k directly
        # (as in test_gauge_fixed_sublaplacian_system()), but avoids explicit
        # mass matrix inverse when testing MixedGaugeFixedSystem below.
        primary_load = (ops.cbd(1).T @ beta) + (ops.mass(1) @ (ops.cbd(0) @ alpha))
        rhs, _ = gauge_sys.build_rhs(primary_load, incompatibility="raise")
        sol = SuperLU(gauge_sys.lhs, backend="scipy")(rhs)
        primary_sol, _ = gauge_sys.unpack_sol(sol)

        d_sol = ops.cbd(1) @ primary_sol
        codiff_sol = ops.codifferential(1, codiff_method="inv_star") @ primary_sol

        coexact_energy = 0.5 * torch.sum(d_sol * (ops.mass(2) @ d_sol), dim=0)
        exact_energy = 0.5 * torch.sum(codiff_sol * (ops.mass(0) @ codiff_sol), dim=0)

        return d_sol, codiff_sol, coexact_energy, exact_energy

    assert torch.autograd.gradcheck(
        gauge_inv_fxn, (vert_coords,), fast_mode=True, nondet_tol=1e-7
    )


def test_mixed_gauge_fixed_system_gauge_invariant_vert_coords_gradcheck(
    simple_sc_mesh: SimplicialMesh,
    simple_sc_disjoint_tris_bc: BoundarySelection,
    device,
):
    """
    Check the MixedGaugeFixedSystem grad through the mesh coordinates (b_k > 0).

    This test is setup to stop gradient through the kernel; as such, the autograd
    gradient agrees with the finite-difference gradient only when the primary load
    is compatible and the loss function is gauge-invariant (e.g., exact and co-exact
    energies).
    """
    base_mesh = simple_sc_mesh.to(dtype=torch.float64, device=device)
    vert_coords = (10.0 * base_mesh.vert_coords.clone()).requires_grad_()
    bc_sel = simple_sc_disjoint_tris_bc.to(device)

    ch_dims = (2,)
    down_scale = 0.5 + random.random()
    up_scale = 0.5 + random.random()

    alpha = torch.randn(
        (bc_sel.n_retained_splx[0], *ch_dims), dtype=torch.float64, device=device
    )
    beta = torch.randn(
        (bc_sel.n_retained_splx[2], *ch_dims), dtype=torch.float64, device=device
    )
    aux_load = torch.randn(
        (bc_sel.n_retained_splx[0], *ch_dims), dtype=torch.float64, device=device
    )

    def gauge_inv_fxn(test_vert_coords):
        mesh = base_mesh.clone()
        mesh.vert_coords = test_vert_coords
        bc_cache = BoundaryRestrictionCache.from_mesh(mesh, bc_sel)
        ops = HodgeOperators(mesh, bc_cache=bc_cache)

        s_1_blocks = ops.weak_laplacian(
            1, laplacian_method="mixed", down_scale=down_scale, up_scale=up_scale
        )
        kernel = ops.harmonic_basis(
            1,
            1,
            harmonic_method="dense",
            down_scale=down_scale,
            up_scale=up_scale,
            verify=False,
        )

        gauge_sys = MixedGaugeFixedSystem(s_1_blocks, kernel)

        primary_load = (ops.cbd(1).T @ (ops.mass(2) @ beta)) + (
            ops.mass(1) @ (ops.cbd(0) @ alpha)
        )
        rhs, _ = gauge_sys.build_rhs(primary_load, aux_load, incompatibility="raise")
        sol = SuperLU(gauge_sys.lhs, backend="scipy")(rhs)

        primary_sol, aux_sol, _ = gauge_sys.unpack_sol(sol)
        d_sol = ops.cbd(1) @ primary_sol

        coexact_energy = 0.5 * torch.sum(d_sol * (ops.mass(2) @ d_sol), dim=0)
        exact_energy = 0.5 * torch.sum(aux_sol * (ops.mass(0) @ aux_sol), dim=0)

        return d_sol, aux_sol, coexact_energy, exact_energy

    assert torch.autograd.gradcheck(
        gauge_inv_fxn, (vert_coords,), fast_mode=True, nondet_tol=1e-7
    )
