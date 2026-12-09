from __future__ import annotations

__all__ = ["BaseDecoupledTensor"]

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Self, overload

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .sparse_decoupled_tensor import SparseDecoupledTensor


def is_scalar_like(other) -> bool:
    """
    Check whether an object is "scalar-like".

    An object is "scalar-like" if it is a float, a int, or a 1D or 0D tensor with
    one element.
    """
    return isinstance(other, float | int) or (
        isinstance(other, Tensor) and (other.numel() == 1) and (other.ndim <= 1)
    )


def validate_matmul_args(
    self: BaseDecoupledTensor, other: BaseDecoupledTensor | Tensor
):
    """
    Check whether the two operands for matmul are valid.

    Matrix multiplication involving `BaseDecoupledTensor`s is currently only
    defined if both of the following conditions are met:

    * The operants are either `BaseDecoupledTensor` or a PyTorch tensor,
    * Any involved `BaseDecoupledTensor` has zero batch dim and zero dense dim,
    * Any involved tensor must be dense and have one or two dimensions.
    """
    if self.n_batch_dim > 0:
        raise NotImplementedError(
            "__matmul__ with batched sparse BaseDecoupledTensor is not supported."
        )

    if self.n_dense_dim > 0:
        raise NotImplementedError(
            "__matmul__ with sparse hybrid BaseDecoupledTensor is not supported."
        )

    match other:
        case BaseDecoupledTensor():
            if other.n_batch_dim > 0:
                raise NotImplementedError(
                    "__matmul__ with batched sparse BaseDecoupledTensor is not supported."
                )

            if other.n_dense_dim > 0:
                raise NotImplementedError(
                    "__matmul__ with sparse hybrid BaseDecoupledTensor is not supported."
                )

        case Tensor():
            if "sparse" in other.layout.__str__():
                raise NotImplementedError(
                    "__matmul__ between a BaseDecoupledTensor and sparse tensor is "
                    "not supported; convert the sparse tensor to a DiagDecoupledTensor "
                    "or SparseDecoupledTensor first."
                )

            if (other.ndim < 1) or (other.ndim > 2):
                raise NotImplementedError(
                    f"__matmul__ with tensor of shape {other.shape} is not supported."
                )

        case _:
            raise TypeError(
                f"__matmul__ between BaseDecoupledTensor and {type(other)} is not supported."
            )


class BaseDecoupledTensor(ABC):
    """An ABC for `DiagDecoupledTensor` and `SparseDecoupledTensor`."""

    values: Tensor

    @classmethod
    @abstractmethod
    def from_tensor(cls, tensor: Tensor) -> BaseDecoupledTensor: ...

    @abstractmethod
    def submatrix(self, row_mask: Tensor, col_mask: Tensor | None = None): ...

    @abstractmethod
    def apply(self, fn: Callable, **kwargs) -> BaseDecoupledTensor: ...

    @abstractmethod
    def __neg__(self) -> Self: ...

    @property
    @abstractmethod
    def tr(self): ...

    @abstractmethod
    def __add__(self, other) -> Self: ...

    @abstractmethod
    def __sub__(self, other) -> Self: ...

    @abstractmethod
    def abs(self) -> Self: ...

    @abstractmethod
    def diagonal(self) -> Tensor: ...

    @abstractmethod
    def __mul__(self, other) -> Self: ...

    def __rmul__(self, other) -> Self:
        return self.__mul__(other)

    @abstractmethod
    def __truediv__(self, other) -> Self: ...

    @overload
    @abstractmethod
    def __matmul__(self, other: SparseDecoupledTensor) -> SparseDecoupledTensor: ...

    @overload
    @abstractmethod
    def __matmul__(self, other: BaseDecoupledTensor) -> BaseDecoupledTensor: ...

    @overload
    @abstractmethod
    def __matmul__(self, other: Tensor) -> Tensor: ...

    @abstractmethod
    def __matmul__(self, other): ...

    @abstractmethod
    def __rmatmul__(self, other): ...

    @property
    @abstractmethod
    def shape(self) -> torch.Size: ...

    @overload
    def size(self, dim: None = None) -> torch.Size: ...

    @overload
    def size(self, dim: int) -> int: ...

    def size(self, dim: int | None = None) -> int | torch.Size:
        """Return the shape of the sparse tensor."""
        if dim is None:
            return self.shape
        else:
            return self.shape[dim]

    @abstractmethod
    def _nnz(self) -> int: ...

    @property
    @abstractmethod
    def n_batch_dim(self) -> int: ...

    @property
    @abstractmethod
    def n_sp_dim(self) -> int: ...

    @property
    @abstractmethod
    def n_dense_dim(self) -> int: ...

    @property
    def n_dim(self) -> int:
        """The total number of dimensions."""
        return self.n_batch_dim + self.n_sp_dim + self.n_dense_dim

    @property
    @abstractmethod
    def T(self) -> Self: ...

    @property
    def dtype(self) -> torch.dtype:
        """The dtype of the `values` tensor."""
        return self.values.dtype

    @property
    def device(self) -> torch.device:
        """The device of the `values` tensor."""
        return self.values.device

    @abstractmethod
    def clone(
        self, memory_format: torch.memory_format = torch.contiguous_format
    ) -> Self: ...

    @abstractmethod
    def detach(self) -> Self: ...

    @property
    def requires_grad(self) -> bool:
        """Whether gradients need to be computed for the `values` tensor."""
        return self.values.requires_grad

    def requires_grad_(self, requires_grad: bool = True) -> Self:
        """
        Change if autograd should record operations on the `values` tensor.

        This function sets the `requires_grad` attribute of `values` in-place, then
        returns the BaseDecoupledTensor itself.
        """
        self.values.requires_grad_(requires_grad)
        return self

    @property
    def grad(self) -> Tensor | None:
        """The gradient computed for the `values` tensor."""
        return self.values.grad

    @grad.setter
    def grad(self, value):
        self.values.grad = value

    @abstractmethod
    def to(self, *args, **kwargs) -> Self: ...

    @abstractmethod
    def to_dense(self) -> Tensor: ...

    @abstractmethod
    def to_sdt(self) -> SparseDecoupledTensor: ...

    @abstractmethod
    def to_sparse_coo(self) -> Tensor: ...

    @abstractmethod
    def to_sparse_csr(self) -> Tensor: ...

    @abstractmethod
    def to_sparse_csc(self) -> Tensor: ...
