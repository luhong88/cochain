try:
    import torch  # noqa: F401

except ImportError:
    raise ImportError("The 'cochain' package requires PyTorch.")
