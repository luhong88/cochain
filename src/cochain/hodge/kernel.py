__all__ = ["HarmonicBasisDiagnostics", "check_harmonic_basis"]

import warnings
from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Float
from torch import Tensor

from ..sparse.decoupled_tensor import BaseDecoupledTensor, SparseDecoupledTensor
from ..sparse.linalg.eigen.base.utils import matrix_inf_norm


@dataclass(frozen=True)
class HarmonicBasisDiagnostics:
    betti: int
    basis: Float[Tensor, "k_splx b_k"]
    cbd_residual: Float[Tensor, ""]
    codiff_residual: Float[Tensor, ""]
    orthonormality_error: Float[Tensor, ""]
    spectral_gap: Float[Tensor, ""] | None


@torch.no_grad()
def check_harmonic_basis(
    betti: int,
    eig_vals: Float[Tensor, " l"],
    eig_vecs: Float[Tensor, "k_splx l"],
    *,
    cbd_km1: Float[SparseDecoupledTensor, "k_splx km1_splx"] | None,
    cbd_k: Float[SparseDecoupledTensor, "kp1_splx k_splx"] | None,
    mass_k: Float[BaseDecoupledTensor, "k_splx k_splx"],
    res_tol: Float[Tensor, ""] | float | Literal["auto"] = "auto",
    ortho_tol: Float[Tensor, ""] | float | Literal["auto"] = "auto",
    gap_rtol: Float[Tensor, ""] | float | Literal["auto"] = "auto",
    gap_atol: Float[Tensor, ""] | float = 0.0,
    on_failure: Literal["raise", "warn", "ignore"] = "warn",
) -> HarmonicBasisDiagnostics:
    inf = float("inf")
    n_eigs = eig_vals.size(0)

    if betti < 0:
        raise ValueError("'betti' must be a nonnegative integer.")
    if n_eigs < betti:
        raise ValueError(
            "The number of resolved eigenvalues cannot be smaller than 'betti'."
        )
    if (eig_vals.ndim != 1) or (eig_vecs.ndim != 2) or (eig_vecs.size(-1) != n_eigs):
        raise ValueError("Inconsistent 'eig_vals' and/or 'eig_vecs' shape.")
    if on_failure not in ("raise", "warn", "ignore"):
        raise ValueError(f"Unrecognized 'on_failure' argument '{on_failure}'.")

    if betti == 0:
        diagnostics = HarmonicBasisDiagnostics(
            betti,
            eig_vecs.new_empty((eig_vecs.size(0), betti)),
            eig_vecs.new_zeros(tuple()),
            eig_vecs.new_zeros(tuple()),
            eig_vecs.new_zeros(tuple()),
            eig_vals.min() if n_eigs > 0 else None,
        )
    else:
        eig_vals_sorted, sort_idx = torch.sort(
            eig_vals, dim=0, descending=False, stable=True
        )
        eig_vecs_sorted = eig_vecs[:, sort_idx]
        basis = eig_vecs_sorted[:, :betti]
        basis_norms = torch.linalg.vector_norm(basis, ord=inf, dim=0)
        m_h = mass_k @ basis

        if (cbd_k is None) or ((cbd_k_norm := matrix_inf_norm(cbd_k)) == 0.0):
            cbd_residual = basis.new_zeros(tuple())
        else:
            cbd_residual = torch.max(
                torch.linalg.vector_norm(cbd_k @ basis, ord=inf, dim=0)
                / (cbd_k_norm * basis_norms)
            )

        if (cbd_km1 is None) or ((cbd_km1_norm := matrix_inf_norm(cbd_km1.T)) == 0.0):
            codiff_residual = basis.new_zeros(tuple())
        else:
            codiff_residual = torch.max(
                torch.linalg.vector_norm(cbd_km1.T @ m_h, ord=inf, dim=0)
                / (cbd_km1_norm * torch.linalg.vector_norm(m_h, ord=inf, dim=0))
            )

        orthonormality_error = torch.linalg.matrix_norm(
            m_h.T @ basis - torch.eye(betti, dtype=basis.dtype, device=basis.device),
            ord=inf,
        )

        if n_eigs > betti:
            spectral_gap = eig_vals_sorted[betti]
        else:
            spectral_gap = None

        diagnostics = HarmonicBasisDiagnostics(
            betti,
            basis,
            cbd_residual,
            codiff_residual,
            orthonormality_error,
            spectral_gap,
        )

    if on_failure != "ignore":
        eps = torch.finfo(diagnostics.basis.dtype).eps
        if res_tol == "auto":
            res_tol = eps ** (1.0 / 3.0)
        if ortho_tol == "auto":
            ortho_tol = eps**0.5
        if gap_rtol == "auto":
            gap_rtol = res_tol

        failures: list[str] = []

        if not (diagnostics.cbd_residual <= res_tol).item():
            failures.append(
                "The harmonic basis coboundary residual check failed "
                f"(residual={diagnostics.cbd_residual.item():.3e}, "
                f"tol={float(res_tol):.3e})."
            )

        if not (diagnostics.codiff_residual <= res_tol).item():
            failures.append(
                "The harmonic basis codifferential residual check failed "
                f"(residual={diagnostics.codiff_residual.item():.3e}, "
                f"tol={float(res_tol):.3e})."
            )

        if not (diagnostics.orthonormality_error <= ortho_tol).item():
            failures.append(
                "The harmonic basis orthonormality error check failed "
                f"(error={diagnostics.orthonormality_error.item():.3e}, "
                f"tol={float(ortho_tol):.3e})."
            )

        if diagnostics.spectral_gap is not None:
            if not (diagnostics.spectral_gap > gap_atol).item():
                failures.append(
                    "The harmonic basis spectral gap check failed "
                    f"(gap={diagnostics.spectral_gap.item():.3e}, "
                    f"atol={float(gap_atol):.3e})."
                )
            elif betti > 0:
                max_harm_eig = torch.max(eig_vals_sorted[:betti].abs())
                gap_thresh = gap_rtol * diagnostics.spectral_gap
                if not (max_harm_eig <= gap_thresh).item():
                    failures.append(
                        "The harmonic basis spectral gap separation check failed "
                        f"(max_harmonic_eig={max_harm_eig.item():.3e}, "
                        f"threshold={gap_thresh.item():.3e}, "
                        f"gap={diagnostics.spectral_gap.item():.3e}, "
                        f"rtol={float(gap_rtol):.3e})."
                    )

        for msg in failures:
            if on_failure == "raise":
                raise ValueError(msg)
            elif on_failure == "warn":
                warnings.warn(msg, UserWarning)

    return diagnostics
