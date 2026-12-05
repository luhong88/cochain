__all__ = ["HarmonicBasisDiagnostics", "check_harmonic_basis"]

from dataclasses import dataclass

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
    b_k: int,
    eig_vals: Float[Tensor, " l"],
    eig_vecs: Float[Tensor, "k_splx l"],
    *,
    cbd_km1: Float[SparseDecoupledTensor, "k_splx km1_splx"] | None,
    cbd_k: Float[SparseDecoupledTensor, "kp1_splx k_splx"] | None,
    mass_k: Float[BaseDecoupledTensor, "k_splx k_splx"],
) -> HarmonicBasisDiagnostics:
    inf = float("inf")
    n_eigs = eig_vals.size(0)

    if b_k < 0:
        raise ValueError("'b_k' must be a nonnegative integer.")
    elif b_k == 0:
        return HarmonicBasisDiagnostics(
            b_k,
            eig_vecs.new_empty((eig_vecs.size(0), b_k)),
            eig_vecs.new_zeros(tuple()),
            eig_vecs.new_zeros(tuple()),
            eig_vecs.new_zeros(tuple()),
            eig_vals.min(),
        )

    if n_eigs < b_k:
        raise ValueError(
            "The number of resolved eigenvalues cannot be smaller than 'b_k'."
        )

    eig_vals_sorted, sort_idx = torch.sort(
        eig_vals, dim=0, descending=False, stable=True
    )
    eig_vecs_sorted = eig_vecs[:, sort_idx]
    basis = eig_vecs_sorted[:, :b_k]
    basis_norm = torch.linalg.matrix_norm(basis, ord=inf)

    if (cbd_k is None) or (cbd_k._nnz() == 0):
        cbd_residual = basis.new_zeros(tuple())
    else:
        cbd_residual = torch.linalg.matrix_norm(cbd_k @ basis, ord=inf) / (
            matrix_inf_norm(cbd_k) * basis_norm
        )

    if (cbd_km1 is None) or (cbd_km1._nnz() == 0):
        codiff_residual = basis.new_zeros(tuple())
    else:
        m_h = mass_k @ basis
        codiff_residual = torch.linalg.matrix_norm(cbd_km1.T @ m_h, ord=inf) / (
            torch.linalg.matrix_norm(m_h, ord=inf) * basis_norm
        )

    orthonormality_error = torch.linalg.matrix_norm(
        basis.T @ mass_k @ basis
        - torch.eye(b_k, dtype=basis.dtype, device=basis.device),
        ord=inf,
    )

    if n_eigs > b_k:
        spectral_gap = eig_vals_sorted[b_k]
    else:
        spectral_gap = None

    return HarmonicBasisDiagnostics(
        b_k,
        basis,
        cbd_residual,
        codiff_residual,
        orthonormality_error,
        spectral_gap,
    )
