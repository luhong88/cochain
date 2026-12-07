import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor


def parse_to(*args, **kwargs):
    # Pop 'copy' out first, as _parse_to doesn't expect it
    copy_flag = kwargs.pop("copy", False)

    # Parse the other arguments using torch's internal module parser
    device, dtype, non_blocking, memory_format = torch._C._nn._parse_to(*args, **kwargs)

    # Resolve an implicit accelerator index (e.g., torch.device("cuda") ->
    # torch.device("cuda:0")) so direct device equality checks match tensor.device.
    if device is not None and device.index is None:
        if device.type == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        elif device.type == "mps" and torch.backends.mps.is_available():
            device = torch.device("mps", 0)

    return device, dtype, copy_flag, non_blocking, memory_format


def to_np(
    tensor: Tensor,
    *,
    dtype: np.dtype | None = None,
    contiguous: bool = False,
) -> npt.NDArray:
    match (dtype, contiguous):
        case (None, False):
            return tensor.detach().cpu().numpy()
        case (None, True):
            return tensor.detach().contiguous().cpu().numpy()
        case (dtype, False):
            return tensor.detach().cpu().numpy().astype(dtype)
        case (dtype, True):
            return tensor.detach().contiguous().cpu().numpy().astype(dtype)


def to_col_major(tensor: Tensor, *, batch_first: bool = False) -> Tensor:
    """
    Convert a PyTorch tensor to column-major layout.

    Parameters
    ----------
    tensor
        The input tensor; tensors with up to 3 dimensions are supported, and no
        assumptions are made about the memory layout of the input tensor.
    batch_first
        Whether to interpret the first dimension of the input tensor as a batch
        dimension. If the first dimension is batch, the input tensor will be
        transformed into a batch of column-major tensors (i.e., the first dimension
        will have the slowest/largest stride).

    Returns
    -------
    strided_tensor
        The input tensor transformed to a column-major memory layout.
    """
    if tensor.ndim < 2:
        # 1D tensors don't have col/row major, just ensure it's contiguous.
        return tensor.contiguous()

    if batch_first:
        match tensor.ndim:
            case 2:
                # Input tensor: (b, r)
                # Col-major stride: (r, 1)
                # Note that this is a batch of 1D vectors; identical to row-major stride.
                s0, s1 = tensor.shape
                expected_stride = (s1, 1)

                output_tensor = tensor.contiguous()

            case 3:
                # Input tensor: (b, r, c)
                # Col-major stride: (r*c, 1, r)
                s0, s1, s2 = tensor.shape
                expected_stride = (s1 * s2, 1, s1)

                if tensor.stride() == expected_stride:
                    output_tensor = tensor
                else:
                    output_tensor = tensor.contiguous().mT.contiguous().mT

            case _:
                raise ValueError(
                    "Tensors with more than three dimensions are not supported."
                )

    else:
        match tensor.ndim:
            case 2:
                # Input tensor: (r, c)
                # Col-major stride: (1, r)
                s0, s1 = tensor.shape
                expected_stride = (1, s0)

                if tensor.stride() == expected_stride:
                    output_tensor = tensor
                else:
                    output_tensor = tensor.T.contiguous().T

            case 3:
                # Input tensor: (x, y, z)
                # Col-major stride: (1, x, x*y)
                s0, s1, s2 = tensor.shape
                expected_stride = (1, s0, s0 * s1)

                if tensor.stride() == expected_stride:
                    output_tensor = tensor
                else:
                    output_tensor = (
                        tensor.contiguous()
                        .transpose(0, -1)
                        .contiguous()
                        .transpose(0, -1)
                    )

            case _:
                raise ValueError(
                    "Tensors with more than three dimensions are not supported."
                )

    # Explicitly enforce the expected stride; necessary for trivial dimensions
    # to be annotated with the correct stride.
    strided_tensor = output_tensor.as_strided(tensor.shape, expected_stride)

    return strided_tensor


def dtype_allclose(actual, expected, **kwargs) -> bool:
    try:
        torch.testing.assert_close(actual, expected, **kwargs)
        return True
    except AssertionError:
        return False


def check_invariants() -> bool:
    """
    Return whether PyTorch sparse tensor invariant checks are currently enabled.

    Passing this value explicitly to PyTorch sparse tensor constructors avoids
    the "implicitly disabled" UserWarning introduced in PyTorch 2.15.
    """
    return torch.sparse.check_sparse_tensor_invariants.is_enabled()
