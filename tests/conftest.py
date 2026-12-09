import os
import random

import numpy as np
import pytest
import torch

from cochain.boundary import BoundarySelection
from cochain.complex import SimplicialMesh
from cochain.datasets import synthetic_tet_meshes, synthetic_tri_meshes

try:
    import cupy  # noqa: F401

    _HAS_CUPY = True

except ImportError:
    _HAS_CUPY = False


try:
    import nvmath.sparse.advanced  # noqa: F401

    _HAS_NVMATH = True

except ImportError:
    _HAS_NVMATH = False

# Disable implicit FMA fusion in the test environment. This is Triton 3.10's upcoming
# default and is preferable for gradcheck.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")


def pytest_addoption(parser):
    """Add a commandline option to specify a global RNG seed."""
    parser.addoption(
        "--rng-seed",
        action="store",
        default=0,
        type=int,
        help="Seed for random number generators. Use -1 for a random seed.",
    )


@pytest.fixture(scope="session")
def session_seed(request):
    """Determine the RNG seed for the entire session."""
    seed_arg = request.config.getoption("--rng-seed")

    if seed_arg == -1:
        seed = int.from_bytes(os.urandom(4), "big")
        print(f"\n[RNG] Using Random Session Seed: {seed}")
    else:
        seed = seed_arg

    return seed


@pytest.fixture(scope="function", autouse=True)
def set_rng(session_seed):
    """
    Reset the RNG state before each test function using the sesion seed.

    Note that 'autouse=True' means this runs automatically for every test.
    """
    torch.manual_seed(session_seed)
    np.random.seed(session_seed)
    random.seed(session_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(session_seed)

    yield


def pytest_configure(config):
    """
    Add custom 'cpu_only' and 'gpu_only' markers.

    These markers mark a test as running exclusively on CPU or GPU.
    """
    config.addinivalue_line("markers", "cpu_only: mark test to run only on cpu.")
    config.addinivalue_line("markers", "gpu_only: mark test to run only on gpu.")
    config.addinivalue_line(
        "markers", "requires_cupy: skip test if cupy is not installed."
    )
    config.addinivalue_line(
        "markers", "requires_nvmath: skip test if nvmath-python is not installed."
    )


def pytest_runtest_setup(item):
    """Define a hook that check for markers and skip the test dynamically."""
    if item.get_closest_marker("requires_cupy"):
        if not _HAS_CUPY:
            pytest.skip("Skipping: CuPy is not installed.")

    if item.get_closest_marker("requires_nvmath"):
        if not _HAS_NVMATH:
            pytest.skip("Skipping: nvmath-python is not installed.")


@pytest.fixture(params=["cpu", "cuda"])
def device(request) -> torch.device:
    """
    Set up a device fixture.

    This fixture is setup such that
    * Tests accepting this fixutre will be run on both CPU and GPU (when available),
    * Tests accepting this fixture but marked as 'cpu_only' will only run on CPU.
    * Tests accepting this fixture but marked as 'gpu_only' will only run on GPU.
    """
    mode = request.param

    if mode == "cuda" and not torch.cuda.is_available():
        pytest.skip("[GPU] Skipping CUDA test: No GPU available.")

    if mode == "cpu" and request.node.get_closest_marker("gpu_only"):
        pytest.skip()

    if mode == "cuda" and request.node.get_closest_marker("cpu_only"):
        pytest.skip()

    return torch.device(mode)


@pytest.fixture(scope="session")
def two_tris_mesh() -> SimplicialMesh:
    return synthetic_tri_meshes.load_two_tris_mesh()


@pytest.fixture(scope="session")
def two_disjoint_tris_mesh() -> SimplicialMesh:
    return synthetic_tri_meshes.load_two_disjoint_tris_mesh()


@pytest.fixture(scope="session")
def square_mesh() -> SimplicialMesh:
    return synthetic_tri_meshes.load_square_mesh()


@pytest.fixture(scope="session")
def tent_mesh() -> SimplicialMesh:
    return synthetic_tri_meshes.load_tent_mesh()


@pytest.fixture(scope="session")
def hollow_tet_mesh() -> SimplicialMesh:
    return synthetic_tri_meshes.load_hollow_tet_mesh()


@pytest.fixture(scope="session")
def icosphere_mesh() -> SimplicialMesh:
    return synthetic_tri_meshes.load_icosphere_mesh(r=1.0, n_sub=1)


@pytest.fixture(scope="session")
def flat_annulus_mesh() -> SimplicialMesh:
    return synthetic_tri_meshes.load_flat_annulus_mesh(
        r_in=0.5,
        r_out=1.0,
        radial_res=3,
        circum_res=24,
    )


@pytest.fixture(scope="session")
def reg_tet_mesh() -> SimplicialMesh:
    return synthetic_tet_meshes.load_regular_tet_mesh()


@pytest.fixture(scope="session")
def two_tets_mesh() -> SimplicialMesh:
    return synthetic_tet_meshes.load_two_tets_mesh()


@pytest.fixture(scope="session")
def simple_sc_mesh() -> SimplicialMesh:
    return synthetic_tet_meshes.load_sc_mesh(dim=3)


@pytest.fixture(scope="session")
def solid_torus_mesh() -> SimplicialMesh:
    return synthetic_tet_meshes.load_solid_torus(
        major_r=1.0, minor_r=0.5, u_res=5, v_res=5, edge_length_frac=1.0
    )


@pytest.fixture(scope="session")
def solid_spherical_shell_mesh() -> SimplicialMesh:
    return synthetic_tet_meshes.load_spherical_shell(
        outer_r=2.0, inner_r=1.0, theta_res=6, phi_res=6, edge_length_frac=0.3
    )


@pytest.fixture(scope="session")
def flat_annulus_inner_bc(flat_annulus_mesh: SimplicialMesh) -> BoundarySelection:
    """Relative BC on the inner boundary circle (r = 0.5) of `flat_annulus_mesh`."""
    inner_edge_mask = flat_annulus_mesh.bd_edge_mask & (
        torch.linalg.vector_norm(
            flat_annulus_mesh.vert_coords[flat_annulus_mesh.edges], dim=-1
        )
        <= 0.75
    ).all(dim=-1)
    return BoundarySelection.from_tangential_bd_mask(flat_annulus_mesh, inner_edge_mask)


@pytest.fixture(scope="session")
def flat_annulus_outer_bc(flat_annulus_mesh: SimplicialMesh) -> BoundarySelection:
    """Relative BC on the outer boundary circle (r = 1.0) of `flat_annulus_mesh`."""
    outer_edge_mask = flat_annulus_mesh.bd_edge_mask & (
        torch.linalg.vector_norm(
            flat_annulus_mesh.vert_coords[flat_annulus_mesh.edges], dim=-1
        )
        >= 0.75
    ).all(dim=-1)
    return BoundarySelection.from_tangential_bd_mask(flat_annulus_mesh, outer_edge_mask)


@pytest.fixture(scope="session")
def solid_spherical_shell_inner_bc(
    solid_spherical_shell_mesh: SimplicialMesh,
) -> BoundarySelection:
    """Relative BC on the inner boundary sphere (r = 1.0) of `solid_spherical_shell_mesh`."""
    inner_surface_mask = solid_spherical_shell_mesh.bd_tri_mask & (
        torch.linalg.vector_norm(
            solid_spherical_shell_mesh.vert_coords[solid_spherical_shell_mesh.tris],
            dim=-1,
        )
        <= 1.5
    ).all(dim=-1)
    return BoundarySelection.from_tangential_bd_mask(
        solid_spherical_shell_mesh, inner_surface_mask
    )


@pytest.fixture(scope="session")
def solid_spherical_shell_outer_bc(
    solid_spherical_shell_mesh: SimplicialMesh,
) -> BoundarySelection:
    """Relative BC on the outer boundary sphere (r = 2.0) of `solid_spherical_shell_mesh`."""
    outer_surface_mask = solid_spherical_shell_mesh.bd_tri_mask & (
        torch.linalg.vector_norm(
            solid_spherical_shell_mesh.vert_coords[solid_spherical_shell_mesh.tris],
            dim=-1,
        )
        >= 1.5
    ).all(dim=-1)
    return BoundarySelection.from_tangential_bd_mask(
        solid_spherical_shell_mesh, outer_surface_mask
    )


@pytest.fixture(scope="session")
def simple_sc_disjoint_tris_bc(simple_sc_mesh: SimplicialMesh) -> BoundarySelection:
    """Relative BC on two disjoint boundary triangles of `simple_sc_mesh` (b_1 = 1)."""
    disjoint_tris_mask = torch.zeros_like(simple_sc_mesh.bd_tri_mask, dtype=torch.bool)
    disjoint_tris_mask[1] = True
    disjoint_tris_mask[27] = True
    return BoundarySelection.from_tangential_bd_mask(simple_sc_mesh, disjoint_tris_mask)
