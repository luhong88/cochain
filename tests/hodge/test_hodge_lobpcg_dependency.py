import pytest

from cochain.hodge.eigen import _preconditioners, lobpcg_

from ._hodge_utils import HodgeOperators


@pytest.mark.gpu_only
def test_shifted_up_precond_import_error(two_tets_mesh, device, monkeypatch):
    monkeypatch.setattr(_preconditioners, "_HAS_NVMATH", False)

    ops = HodgeOperators(two_tets_mesh.to(device))
    l = 3
    laplacian = ops.weak_laplacian(1, laplacian_method="mixed")

    with pytest.raises(ImportError):
        lobpcg_.mixed_weak_laplacian_lobpcg(
            laplacian,
            n=2 * l,
            l=l,
            lobpcg_config=lobpcg_.LOBPCGConfig(largest=False),
            precond_config=lobpcg_.LaplacianLOBPCGPrecondConfig(
                method="shifted_up", star_k=ops.star(1)
            ),
        )


@pytest.mark.gpu_only
def test_shifted_lumped_precond_import_error(two_tets_mesh, device, monkeypatch):
    monkeypatch.setattr(_preconditioners, "_HAS_NVMATH", False)

    ops = HodgeOperators(two_tets_mesh.to(device))
    l = 3
    laplacian = ops.weak_laplacian(1, laplacian_method="mixed")

    with pytest.raises(ImportError):
        lobpcg_.mixed_weak_laplacian_lobpcg(
            laplacian,
            n=2 * l,
            l=l,
            lobpcg_config=lobpcg_.LOBPCGConfig(largest=False),
            precond_config=lobpcg_.LaplacianLOBPCGPrecondConfig(
                method="shifted_lumped",
                star_km1=ops.star(0),
                star_k=ops.star(1),
            ),
        )
