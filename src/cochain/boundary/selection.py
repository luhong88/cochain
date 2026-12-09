from __future__ import annotations

__all__ = ["BoundarySelection"]

from dataclasses import dataclass
from functools import cached_property

import torch
from jaxtyping import Bool, Float, Int64
from torch import Tensor

from ..complex import SimplicialMesh
from ..utils.parsing import parse_to
from .detection import detect_mesh_boundaries


@dataclass(frozen=True, eq=False)
class BoundarySelection:
    """
    Select the tangential boundary subcomplex of a simplicial mesh.

    The factory methods construct absolute, relative, or mixed boundary condition
    selections and ensure downward closure of the selected codim-one boundary simplices.
    Cochain helpers gather from and scatter into the resulting retained and constrained
    spaces.

    Parameters
    ----------
    constrained_mask
        A tuple of boolean masks. `constrained_mask[k]` marks the k-simplices
        in the tangential boundary subcomplex.

    Attributes
    ----------
    constrained_idx
        Indices selected by `constrained_mask` in global simplex order.
    retained_mask
        Complements of `constrained_mask` in each degree.
    retained_idx
        Indices selected by `retained_mask` in global simplex order.
    n_retained_verts
        The number of retained vertices.
    n_retained_edges
        The number of retained canonical edges.
    n_retained_tris
        The number of retained canonical triangles.
    n_retained_tets
        The number of retained canonical tetrahedra.
    n_retained_splx
        A tuple where `n_retained_splx[k]` is the number of retained canonical
        k-simplices.
    device
        The device of the `constrained_mask` tensors.

    Notes
    -----
    In general, a k-cochain in the tangential boundary subcomplex is a constrained
    k-simplex, and a k-cochain in the complement is a retained k-simplex; similar
    terminologies are used to describe the coefficients of a k-cochain on the
    constrained/retained k-simplices.
    """

    constrained_mask: tuple[
        Bool[Tensor, " vert"],
        Bool[Tensor, " edge"],
        Bool[Tensor, " tri"],
        Bool[Tensor, " tet"],
    ]

    def __post_init__(self):
        # Enforce dtype and ownership.
        object.__setattr__(
            self,
            "constrained_mask",
            tuple(
                mask.to(dtype=torch.bool, copy=True) for mask in self.constrained_mask
            ),
        )

        # Check device/dtype consistency.
        for mask in self.constrained_mask[1:]:
            assert mask.dtype == self.constrained_mask[0].dtype
            assert mask.device == self.constrained_mask[0].device

    @cached_property
    def constrained_idx(
        self,
    ) -> tuple[
        Int64[Tensor, " constrained_vert"],
        Int64[Tensor, " constrained_edge"],
        Int64[Tensor, " constrained_tri"],
        Int64[Tensor, " constrained_tet"],
    ]:
        return tuple(torch.argwhere(mask).flatten() for mask in self.constrained_mask)  # ty: ignore[invalid-explicit-return]

    @cached_property
    def retained_mask(
        self,
    ) -> tuple[
        Bool[Tensor, " vert"],
        Bool[Tensor, " edge"],
        Bool[Tensor, " tri"],
        Bool[Tensor, " tet"],
    ]:
        return tuple(~mask for mask in self.constrained_mask)  # ty: ignore[invalid-explicit-return]

    @cached_property
    def retained_idx(
        self,
    ) -> tuple[
        Int64[Tensor, " retained_vert"],
        Int64[Tensor, " retained_edge"],
        Int64[Tensor, " retained_tri"],
        Int64[Tensor, " retained_tet"],
    ]:
        return tuple(torch.argwhere(mask).flatten() for mask in self.retained_mask)  # ty: ignore[invalid-explicit-return]

    @property
    def n_retained_verts(self) -> int:
        return self.retained_idx[0].shape[0]

    @property
    def n_retained_edges(self) -> int:
        return self.retained_idx[1].shape[0]

    @property
    def n_retained_tris(self) -> int:
        return self.retained_idx[2].shape[0]

    @property
    def n_retained_tets(self) -> int:
        return self.retained_idx[3].shape[0]

    @property
    def n_retained_splx(self) -> tuple[int, int, int, int]:
        return (
            self.n_retained_verts,
            self.n_retained_edges,
            self.n_retained_tris,
            self.n_retained_tets,
        )

    @property
    def device(self) -> torch.device:
        """The device of the `constrained_mask` tensors."""
        return self.constrained_mask[0].device

    @classmethod
    def from_absolute_bc(cls, mesh: SimplicialMesh):
        """Create a `BoundarySelection` for a mesh with absolute boundary condition."""
        constrained_masks = tuple(
            torch.zeros(
                n_splx,
                dtype=torch.bool,
                device=mesh.device,
            )
            for n_splx in mesh.n_splx
        )
        return cls(constrained_masks)  # ty: ignore[invalid-argument-type]

    @classmethod
    def from_relative_bc(cls, mesh: SimplicialMesh):
        """Create a `BoundarySelection` for a mesh with relative boundary condition."""
        constrained_masks = detect_mesh_boundaries(mesh.cbd)
        return cls(constrained_masks)

    @classmethod
    def from_tangential_bd_mask(
        cls, mesh: SimplicialMesh, tangent_mask_km1: Bool[Tensor, " km1_splx"]
    ):
        """
        Create a `BoundarySelection` for a mesh with mixed boundary condition.

        The `tangent_mask_km1` argument marks the codim-one simplices in the
        tangential boundary subcomplex.
        """
        # Check that the input mask is indeed a subset of the (k-1)-dim bd mask.
        # In logic, (p -> q) is equivalent to (~p | q).
        if not torch.all(~tangent_mask_km1 | mesh.bd_mask[mesh.dim - 1]):
            raise ValueError(
                "The input 'tangent_mask_km1' is not a subset of the "
                "(k-1)-dimensional boundary simplices."
            )

        constrained_masks = detect_mesh_boundaries(
            mesh.cbd, bd_mask_km1=tangent_mask_km1
        )
        return cls(constrained_masks)

    def extract_retained(
        self, k: int, k_cochain: Float[Tensor, " k_splx *ch"]
    ) -> Float[Tensor, " retained_k_splx *ch"]:
        """
        Restrict a full cochain to its retained coefficients.

        Parameters
        ----------
        k
            Cochain degree.
        k_cochain : [k_splx, *ch]
            Full cochain, with optional trailing dimensions.

        Returns
        -------
        retained_cochain : [retained_k_splx, *ch]
            Coefficients on retained k-simplices, in global simplex order.
        """
        return k_cochain[self.retained_mask[k]]

    def embed_retained(
        self, k: int, k_cochain: Float[Tensor, " retained_k_splx *ch"]
    ) -> Float[Tensor, " k_splx *ch"]:
        """
        Prolong retained coefficients to a full cochain by zero extension.

        Parameters
        ----------
        k
            Cochain degree.
        k_cochain : [retained_k_splx, *ch]
            Retained coefficients, with optional trailing dimensions.

        Returns
        -------
        full_cochain : [k_splx, *ch]
            Full cochain with zeros on constrained k-simplices.
        """
        full_cochain = k_cochain.new_zeros(
            (self.constrained_mask[k].size(0), *k_cochain.shape[1:])
        )
        full_cochain[self.retained_idx[k]] = k_cochain
        return full_cochain

    def extract_constrained(
        self, k: int, k_cochain: Float[Tensor, " k_splx *ch"]
    ) -> Float[Tensor, " constrained_k_splx *ch"]:
        """
        Gather a full cochain's constrained coefficients.

        Parameters
        ----------
        k
            Cochain degree.
        k_cochain : [k_splx, *ch]
            Full cochain, with optional trailing dimensions.

        Returns
        -------
        constrained_cochain : [constrained_k_splx, *ch]
            Coefficients on constrained k-simplices, in global simplex order.
        """
        return k_cochain[self.constrained_mask[k]]

    def embed_constrained(
        self, k: int, k_cochain: Float[Tensor, " constrained_k_splx *ch"]
    ) -> Float[Tensor, " k_splx *ch"]:
        """
        Scatter constrained coefficients into a full cochain by zero extension.

        Parameters
        ----------
        k
            Cochain degree.
        k_cochain : [constrained_k_splx, *ch]
            Constrained coefficients, with optional trailing dimensions.

        Returns
        -------
        full_cochain : [k_splx, *ch]
            Full cochain with zeros on retained k-simplices.
        """
        full_cochain = k_cochain.new_zeros(
            (self.constrained_mask[k].size(0), *k_cochain.shape[1:])
        )
        full_cochain[self.constrained_idx[k]] = k_cochain
        return full_cochain

    def to(self, *args, **kwargs) -> BoundarySelection:
        """
        Perform device conversion.

        This function ignores dtype conversions and `memory_format` arguments and
        applies the rest to all tensor attributes attached to the `BoundarySelection`,
        including any cached index and mask tensors.
        """
        # Parse input arguments.
        device, dtype, copy_flag, non_blocking, memory_format = parse_to(
            *args, **kwargs
        )

        # If no device change occurs and copy=False, then return self, since
        # the other to() arguments are irrelevant to boundary selection.
        device_unchanged = (device is None) or (torch.device(device) == self.device)
        if device_unchanged and not copy_flag:
            return self

        # Ignore the copy_flag for constrained_mask since this tuple of tensors
        # are force copied in post init.
        new_constrained_mask = tuple(
            mask.to(device=device, non_blocking=non_blocking)
            for mask in self.constrained_mask
        )

        new_bc_sel = BoundarySelection(new_constrained_mask)  # ty: ignore[invalid-argument-type]

        # Handle the cached index and mask tensors.
        cached_tensor_tuples = [
            "constrained_idx",
            "retained_mask",
            "retained_idx",
        ]

        for attr in cached_tensor_tuples:
            if attr in self.__dict__:
                new_bc_sel.__dict__[attr] = tuple(
                    tensor.to(device=device, copy=copy_flag, non_blocking=non_blocking)
                    for tensor in self.__dict__[attr]
                )

        return new_bc_sel
