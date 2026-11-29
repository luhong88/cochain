import pytest
import torch
from einops import einsum
from jaxtyping import Float
from torch import Tensor

from cochain.hodge.gauge import GaugeFixedSystem
from cochain.metric.tet import tet_masses
from cochain.sparse.decoupled_tensor import BaseDecoupledTensor
from cochain.sparse.linalg.eigen import solve_dense_gep
from cochain.sparse.linalg.solvers import SuperLU

from . import _tet_utils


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
        ("two_tets_mesh", [1, 0, 0, 0]),
        ("solid_torus_mesh", [1, 1, 0, 0]),
        ("solid_spherical_shell_mesh", [1, 0, 1, 0]),
    ],
)
def test_gauge_fixed_system_min_norm_sol(mesh, bettis, request, device):
    """Test that the GaugeFixedSystem produces minimum-M-norm solutions with zero gauge constraint target."""
    mesh = request.getfixturevalue(mesh).to(dtype=torch.float64, device=device)

    for k, (betti, kwargs) in enumerate(
        zip(
            bettis,
            (
                {"method": "consistent"},
                {},
                {"method": "inv_star"},
                {"method": "inv_star"},
            ),
            strict=True,
        )
    ):
        s_k = getattr(_tet_utils, f"weak_laplacian_{k}")(mesh, **kwargs)
        m_k = getattr(tet_masses, f"mass_{k}")(mesh)

        s_k_dense = s_k.to_dense()
        m_k_dense = m_k.to_dense()

        if betti > 0:
            # Use the dense GEP util here instead of LOBPCG, because the dense
            # GEP is more robust for small systems for which LOBPCG fails.
            _, eig_vecs = solve_dense_gep(s_k_dense, m_k_dense)
            kernel = eig_vecs[:, :betti]
        else:
            # For b_k = 0, the GaugeFixedSystem should be a simple pass through.
            kernel = m_k_dense.new_empty((m_k.size(-1), 0))

        gauge_sys = GaugeFixedSystem(s_k, m_k, kernel)
        solver = SuperLU(gauge_sys.lhs, backend="scipy")

        weak_load = _get_compatible_load(
            load=torch.randn((m_k.size(-1), 3), dtype=m_k.dtype, device=m_k.device),
            mass=m_k,
            kernel=kernel,
        )
        primary_sol_true = _min_m_norm_solve(a=s_k_dense, b=weak_load, m=m_k_dense)

        # First test with compatible loads.
        rhs, _ = gauge_sys.build_rhs(weak_load, incompatibility="raise")
        sol = solver(rhs)
        primary_sol, lagrange_mult = gauge_sys.unpack_sol(sol)

        torch.testing.assert_close(primary_sol, primary_sol_true)
        # When the load is compatible, the Lagrange multiplier should be zero.
        torch.testing.assert_close(lagrange_mult, torch.zeros_like(lagrange_mult))

        # Then test with incompatible loads when the kernel is nontrivial.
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
