import math
import warnings

import pytest
import torch

from cochain.hodge.kernel import HarmonicBasisDiagnostics, check_harmonic_basis
from cochain.sparse.decoupled_tensor import DiagDecoupledTensor, SparseDecoupledTensor


@pytest.fixture()
def synthetic_system():
    """
    Build a 4-DOF synthetic cochain system with b_k = 2.

    The M_k-orthonormal basis splits cleanly into:
    - cols 0, 1: harmonic (closed and co-closed, eigenvalue 0)
    - col 2: exact (closed, not co-closed, eigenvalue 1.5)
    - col 3: co-exact (co-closed, not closed, eigenvalue 4.0)
    """
    dtype = torch.float64
    mass_diag = torch.tensor([2.0, 4.0, 1.0, 9.0], dtype=dtype)
    mass_k = DiagDecoupledTensor(mass_diag)

    cbd_km1 = SparseDecoupledTensor.from_tensor(
        torch.tensor([[0.0], [0.0], [1.0], [0.0]], dtype=dtype)
    )
    cbd_k = SparseDecoupledTensor.from_tensor(
        torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=dtype)
    )

    eig_vals = torch.tensor([0.0, 0.0, 1.5, 4.0], dtype=dtype)
    eig_vecs = torch.diag(mass_diag.rsqrt())

    return cbd_km1, cbd_k, mass_k, eig_vals, eig_vecs


def test_sorting_and_valid_diagnostics(synthetic_system):
    cbd_km1, cbd_k, mass_k, eig_vals, eig_vecs = synthetic_system

    # Pass eigenvalues/eigenvectors in unsorted order.
    perm = torch.tensor([3, 1, 2, 0])
    diag = check_harmonic_basis(
        betti=2,
        eig_vals=eig_vals[perm],
        eig_vecs=eig_vecs[:, perm],
        cbd_km1=cbd_km1,
        cbd_k=cbd_k,
        mass_k=mass_k,
        on_failure="raise",
    )

    assert isinstance(diag, HarmonicBasisDiagnostics)
    assert diag.betti == 2
    assert diag.basis.shape == (4, 2)
    torch.testing.assert_close(
        diag.cbd_residual, torch.tensor(0.0, dtype=torch.float64)
    )
    torch.testing.assert_close(
        diag.codiff_residual, torch.tensor(0.0, dtype=torch.float64)
    )
    torch.testing.assert_close(
        diag.orthonormality_error, torch.tensor(0.0, dtype=torch.float64)
    )
    assert diag.spectral_gap is not None
    torch.testing.assert_close(
        diag.spectral_gap, torch.tensor(1.5, dtype=torch.float64)
    )

    # When n_eigs == betti, spectral_gap should be None.
    diag_no_gap = check_harmonic_basis(
        betti=2,
        eig_vals=eig_vals[:2],
        eig_vecs=eig_vecs[:, :2],
        cbd_km1=cbd_km1,
        cbd_k=cbd_k,
        mass_k=mass_k,
        on_failure="raise",
    )
    assert diag_no_gap.spectral_gap is None


@pytest.mark.parametrize(
    "failure_mode, expected_match",
    [
        ("closedness", "coboundary residual check failed"),
        ("coclosedness", "codifferential residual check failed"),
        ("orthonormality", "orthonormality error check failed"),
        ("gap_floor", "spectral gap check failed"),
        ("gap_floor_betti_zero", "spectral gap check failed"),
        ("gap_separation", "spectral gap separation check failed"),
    ],
)
def test_failure_detection(failure_mode, expected_match, synthetic_system):
    cbd_km1, cbd_k, mass_k, eig_vals, eig_vecs = synthetic_system

    betti = 2
    gap_atol = 0.0
    theta = 0.1

    match failure_mode:
        case "closedness":
            # Rotate h_0 toward the co-exact vector: stays co-closed and M-orthonormal.
            eig_vecs = eig_vecs.clone()
            eig_vecs[:, 0] = (
                math.cos(theta) * eig_vecs[:, 0] + math.sin(theta) * eig_vecs[:, 3]
            )
        case "coclosedness":
            # Rotate h_0 toward the exact vector: stays closed and M-orthonormal.
            eig_vecs = eig_vecs.clone()
            eig_vecs[:, 0] = (
                math.cos(theta) * eig_vecs[:, 0] + math.sin(theta) * eig_vecs[:, 2]
            )
        case "orthonormality":
            # Scale h_0: stays closed and co-closed, violates M-orthonormality.
            eig_vecs = eig_vecs.clone()
            eig_vecs[:, 0] = 2.0 * eig_vecs[:, 0]
        case "gap_floor":
            eig_vals = eig_vals.clone()
            eig_vals[2] = 1e-6
            gap_atol = 1e-4
        case "gap_floor_betti_zero":
            betti = 0
            eig_vals = torch.tensor([0.0, 1.5], dtype=torch.float64)
            eig_vecs = eig_vecs[:, :2]
        case "gap_separation":
            # Negative near-zero harmonic eigenvalue whose magnitude violates gap_rtol.
            eig_vals = eig_vals.clone()
            eig_vals[0] = -1e-2

    with pytest.raises(ValueError, match=expected_match):
        check_harmonic_basis(
            betti=betti,
            eig_vals=eig_vals,
            eig_vecs=eig_vecs,
            cbd_km1=cbd_km1,
            cbd_k=cbd_k,
            mass_k=mass_k,
            gap_atol=gap_atol,
            on_failure="raise",
        )


def test_on_failure_policies(synthetic_system):
    cbd_km1, cbd_k, mass_k, eig_vals, eig_vecs = synthetic_system

    # Violate both closedness and orthonormality simultaneously.
    bad_vecs = eig_vecs.clone()
    bad_vecs[:, 0] = 2.0 * bad_vecs[:, 0] + 0.5 * bad_vecs[:, 3]

    kwargs = dict(
        betti=2,
        eig_vals=eig_vals,
        eig_vecs=bad_vecs,
        cbd_km1=cbd_km1,
        cbd_k=cbd_k,
        mass_k=mass_k,
    )

    with pytest.raises(ValueError) as exc_info:
        check_harmonic_basis(**kwargs, on_failure="raise")

    msg = str(exc_info.value)
    assert "coboundary residual check failed" in msg
    assert "orthonormality error check failed" in msg

    with pytest.warns(UserWarning) as record:
        diag_warn = check_harmonic_basis(**kwargs, on_failure="warn")

    assert len(record) == 2
    assert diag_warn.cbd_residual.item() > 0.0
    assert diag_warn.orthonormality_error.item() > 0.0

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        diag_ignore = check_harmonic_basis(**kwargs, on_failure="ignore")

    assert len(record) == 0
    torch.testing.assert_close(diag_ignore.cbd_residual, diag_warn.cbd_residual)
    torch.testing.assert_close(
        diag_ignore.orthonormality_error, diag_warn.orthonormality_error
    )


def test_edge_cases_and_input_validation(synthetic_system):
    cbd_km1, cbd_k, mass_k, eig_vals, eig_vecs = synthetic_system

    # betti == 0 with positive eigenvalues.
    diag_b0 = check_harmonic_basis(
        betti=0,
        eig_vals=torch.tensor([4.0, 1.5], dtype=torch.float64),
        eig_vecs=eig_vecs[:, 2:],
        cbd_km1=cbd_km1,
        cbd_k=cbd_k,
        mass_k=mass_k,
        on_failure="raise",
    )
    assert diag_b0.basis.shape == (4, 0)
    assert diag_b0.cbd_residual.item() == 0.0
    assert diag_b0.codiff_residual.item() == 0.0
    assert diag_b0.orthonormality_error.item() == 0.0
    assert diag_b0.spectral_gap is not None
    torch.testing.assert_close(
        diag_b0.spectral_gap, torch.tensor(1.5, dtype=torch.float64)
    )

    # betti == 0 with empty spectrum.
    diag_b0_empty = check_harmonic_basis(
        betti=0,
        eig_vals=torch.empty(0, dtype=torch.float64),
        eig_vecs=torch.empty((4, 0), dtype=torch.float64),
        cbd_km1=cbd_km1,
        cbd_k=cbd_k,
        mass_k=mass_k,
        on_failure="raise",
    )
    assert diag_b0_empty.basis.shape == (4, 0)
    assert diag_b0_empty.spectral_gap is None

    # None and zero-nnz coboundary operators should yield 0 residual (not NaN).
    zero_cbd_km1 = SparseDecoupledTensor.from_tensor(
        torch.zeros((4, 1), dtype=torch.float64)
    )
    zero_cbd_k = SparseDecoupledTensor.from_tensor(
        torch.zeros((1, 4), dtype=torch.float64)
    )

    for d_km1, d_k in [(None, None), (zero_cbd_km1, zero_cbd_k)]:
        diag_zero_op = check_harmonic_basis(
            betti=2,
            eig_vals=eig_vals,
            eig_vecs=eig_vecs,
            cbd_km1=d_km1,
            cbd_k=d_k,
            mass_k=mass_k,
            on_failure="raise",
        )
        assert diag_zero_op.cbd_residual.item() == 0.0
        assert diag_zero_op.codiff_residual.item() == 0.0

    # Input validation guards.
    with pytest.raises(ValueError, match="nonnegative"):
        check_harmonic_basis(
            betti=-1,
            eig_vals=eig_vals,
            eig_vecs=eig_vecs,
            cbd_km1=cbd_km1,
            cbd_k=cbd_k,
            mass_k=mass_k,
        )
    with pytest.raises(ValueError, match="smaller than 'betti'"):
        check_harmonic_basis(
            betti=5,
            eig_vals=eig_vals,
            eig_vecs=eig_vecs,
            cbd_km1=cbd_km1,
            cbd_k=cbd_k,
            mass_k=mass_k,
        )
    with pytest.raises(ValueError, match="shape"):
        check_harmonic_basis(
            betti=2,
            eig_vals=eig_vals,
            eig_vecs=eig_vecs[:, :3],
            cbd_km1=cbd_km1,
            cbd_k=cbd_k,
            mass_k=mass_k,
        )
    with pytest.raises(ValueError, match="on_failure"):
        check_harmonic_basis(
            betti=2,
            eig_vals=eig_vals,
            eig_vecs=eig_vecs,
            cbd_km1=cbd_km1,
            cbd_k=cbd_k,
            mass_k=mass_k,
            on_failure="invalid",
        )
