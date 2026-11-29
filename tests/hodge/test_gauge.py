import pytest
import torch
from einops import einsum
from jaxtyping import Float
from torch import Tensor

from cochain.complex import SimplicialMesh
from cochain.hodge.gauge import GaugeFixedSystem
from cochain.metric.tet import tet_masses
from cochain.metric.tri import tri_hodge_stars
from cochain.sparse.decoupled_tensor import BaseDecoupledTensor
from cochain.sparse.linalg.eigen import solve_dense_gep
from cochain.sparse.linalg.solvers import SuperLU

from . import _tet_utils, _tri_utils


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
    a_tilde = torch.linalg.solve_triangular(l.T, a, upper=True, left=False)

    # Minimum Euclidean-norm solution in y-space via pseudoinverse.
    y = torch.linalg.pinv(a_tilde, rtol=rtol) @ b_mat
    # Transform back: solve L.T @ x = y.
    x = torch.linalg.solve_triangular(l.T, y, upper=True, left=True)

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
def test_gauge_fixed_system(mesh, bettis, request, device):
    mesh: SimplicialMesh = request.getfixturevalue(mesh).to(
        dtype=torch.float64, device=device
    )

    ch_dims = (3,)

    tri_laplacian_kwargs = {"dual_complex": "barycentric"}
    tri_hodge_star_kwargs = [{}, {"dual_complex": "barycentric"}, {}]
    tet_kwargs = [
        {"method": "consistent"},
        {},
        {"method": "inv_star"},
        {"method": "inv_star"},
    ]

    for k, betti in enumerate(bettis):
        if mesh.dim == 2:
            l_k = getattr(_tri_utils, f"hodge_laplacian_{k}")(
                mesh, **tri_laplacian_kwargs
            )
            m_k = getattr(tri_hodge_stars, f"star_{k}")(
                mesh, **tri_hodge_star_kwargs[k]
            )
            s_k = m_k @ l_k

        elif mesh.dim == 3:
            s_k = getattr(_tet_utils, f"weak_laplacian_{k}")(mesh, **tet_kwargs[k])
            m_k = getattr(tet_masses, f"mass_{k}")(mesh)

        else:
            raise ValueError()

        s_k_dense = s_k.to_dense()
        m_k_dense = m_k.to_dense()

        n_k_splx = m_k.size(-1)

        if betti > 0:
            # Use the dense GEP util here instead of LOBPCG, because the dense
            # GEP is more robust for small systems for which LOBPCG fails.
            _, eig_vecs = solve_dense_gep(s_k_dense, m_k_dense)
            kernel = eig_vecs[:, :betti]
        else:
            # For b_k = 0, the GaugeFixedSystem should be a simple pass through.
            kernel = m_k_dense.new_empty((n_k_splx, 0))

        gauge_sys = GaugeFixedSystem(s_k, m_k, kernel)
        solver = SuperLU(gauge_sys.lhs, backend="scipy")

        weak_load = _get_compatible_load(
            load=torch.randn((n_k_splx, *ch_dims), dtype=m_k.dtype, device=m_k.device),
            mass=m_k,
            kernel=kernel,
        )
        primary_sol_true = _min_m_norm_solve(a=s_k_dense, b=weak_load, m=m_k_dense)

        # (1) Compatible loads with zero gauge constraints.
        # Minimum-M-norm primary sol + zero Lagrange multiplier.
        rhs, _ = gauge_sys.build_rhs(weak_load, incompatibility="raise")
        sol = solver(rhs)
        primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

        torch.testing.assert_close(primary_sol, primary_sol_true)
        torch.testing.assert_close(lagrange_mult, torch.zeros_like(lagrange_mult))

        # (2) Incompatible loads with zero gauge constraints (nontrivial kernel).
        # Minimum-M-norm primary sol + nonzero Lagrange multiplier.
        if betti > 0:
            # The incompatible weak load component lives in span(M_k@H).
            incompat_load = weak_load + (m_k @ kernel[:, [0]])
            rhs, compatibility = gauge_sys.build_rhs(
                incompat_load, incompatibility="project"
            )
            assert not compatibility.all_compatible.item()

            sol = solver(rhs)
            primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)
            lagrange_mult_true = kernel.T @ incompat_load

            torch.testing.assert_close(primary_sol, primary_sol_true)
            torch.testing.assert_close(lagrange_mult, lagrange_mult_true)

        # (3) Compatible loads with nonzero gauge constraints (nontrivial kernel).
        # Non-minimum-norm primary sol + zero Lagrange multiplier.
        if betti > 0:
            gauge_constraint = torch.randn(
                (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
            )
            null_component = kernel @ gauge_constraint

            rhs, _ = gauge_sys.build_rhs(
                weak_load, gauge_constraint, incompatibility="raise"
            )
            sol = solver(rhs)
            primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

            torch.testing.assert_close(primary_sol, primary_sol_true + null_component)
            torch.testing.assert_close(lagrange_mult, torch.zeros_like(lagrange_mult))

        # (4) Zero primary loads with nonzero gauge constraints (nontrivial kernel).
        # Primary sol in the kernel + zero Lagrange multiplier.
        if betti > 0:
            rhs, _ = gauge_sys.build_rhs(
                None, gauge_constraint, incompatibility="raise"
            )
            sol = solver(rhs)
            primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

            torch.testing.assert_close(primary_sol, null_component)
            torch.testing.assert_close(lagrange_mult, torch.zeros_like(lagrange_mult))

        # (5) Incompatible loads with nonzero gauge constraints (nontrivial kernel).
        # Non-minimum-norm primary sol + nonzero Lagrange multiplier.
        if betti > 0:
            rhs, compatibility = gauge_sys.build_rhs(
                incompat_load, gauge_constraint, incompatibility="project"
            )
            assert not compatibility.all_compatible.item()

            sol = solver(rhs)
            primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

            torch.testing.assert_close(primary_sol, primary_sol_true + null_component)
            torch.testing.assert_close(lagrange_mult, lagrange_mult_true)

        # (6) Nonzero gauge constraints (trivial kernel).
        # No-op (equal to (1) for trivial kernel).
        if betti == 0:
            gauge_constraint = torch.randn(
                (betti, *ch_dims), dtype=kernel.dtype, device=kernel.device
            )

            rhs, _ = gauge_sys.build_rhs(
                weak_load, gauge_constraint, incompatibility="raise"
            )
            sol = solver(rhs)
            primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

            torch.testing.assert_close(primary_sol, primary_sol_true)
            torch.testing.assert_close(lagrange_mult, torch.zeros_like(lagrange_mult))
