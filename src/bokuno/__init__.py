"""bokuno: mokuro-compatible manga OCR on the CPU with PP-OCRv6_manga, without torch."""

__version__ = "0.1.0"

__all__ = ["Bokuno", "PageOcr", "Volume", "__version__"]


def __getattr__(name):
    # Lazy, so that bokuno.html (and .volume) import without the OCR packages
    # (onnxruntime, opencv, pyclipper): an app can write viewers with the standard library.
    if name == "PageOcr":
        from .page import PageOcr

        return PageOcr
    if name in ("Bokuno", "Volume"):
        from . import volume

        return getattr(volume, name)
    raise AttributeError(name)
