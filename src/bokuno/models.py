"""Model files: which ones, from where, and loading them into ONNX Runtime."""

from __future__ import annotations

import contextlib
import io
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ID = "Kellenok/PP-OCRv6_manga"
# Tag v0.3. A commit hash, not the tag, so a moved tag can't change our output.
REVISION = "d65838996a00ef6b1c73ca3a700d7a8c5fbbef8a"
MODEL_VERSION = "v0.3"

DET_FILE = "det/manga_det.onnx"
REC_FILE = "rec/manga_rec.onnx"
DICT_FILE = "ppocrv6_dict.txt"
FILES = (DET_FILE, REC_FILE, DICT_FILE)


@dataclass(frozen=True)
class ModelPaths:
    det: Path
    rec: Path
    dict: Path


def _local(root: Path) -> ModelPaths:
    return ModelPaths(root / DET_FILE, root / REC_FILE, root / DICT_FILE)


def model_paths(model_dir: str | os.PathLike | None = None, download: bool = True) -> ModelPaths:
    """Where the model files are, downloading them first if needed.

    model_dir: a folder holding det/, rec/ and the dict, laid out as in the
    Hugging Face repo. Without it, the files come from the Hugging Face cache.
    """
    if model_dir is not None:
        paths = _local(Path(model_dir))
        missing = [p for p in (paths.det, paths.rec, paths.dict) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing model files: {', '.join(map(str, missing))}")
        return paths

    from huggingface_hub import snapshot_download

    try:
        root = snapshot_download(REPO_ID, revision=REVISION, allow_patterns=list(FILES), local_files_only=True)
        paths = _local(Path(root))
        if all(p.is_file() for p in (paths.det, paths.rec, paths.dict)):
            return paths
    except Exception:
        pass
    if not download:
        raise FileNotFoundError(f"{REPO_ID} ({MODEL_VERSION}) is not downloaded")
    root = snapshot_download(REPO_ID, revision=REVISION, allow_patterns=list(FILES))
    return _local(Path(root))


def load_vocab(path: Path) -> list[str]:
    """CTC classes: index 0 is the blank, then the dict lines, then a space (PaddleOCR's layout)."""
    with open(path, encoding="utf-8") as f:
        return ["<blank>"] + [line.rstrip("\r\n") for line in f] + [" "]


DEVICES = ("auto", "cpu", "cuda")
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"

# Per-shape cuDNN tuning ("EXHAUSTIVE", the default) would rerun for every new line width.
CUDA_OPTIONS = {"cudnn_conv_algo_search": "HEURISTIC"}


class DeviceError(RuntimeError):
    pass


def import_ort():
    try:
        import onnxruntime as ort
    except ImportError:
        raise DeviceError(
            "ONNX Runtime is missing. Install bokuno with one of: "
            'pip install "bokuno[cpu]"  or  pip install "bokuno[cuda]" (NVIDIA)'
        ) from None
    return ort


def cuda_compiled() -> bool:
    """True when the installed ONNX Runtime is the CUDA build (says nothing about the GPU)."""
    return CUDA in import_ort().get_available_providers()


def _preload_cuda(ort) -> None:
    # onnxruntime-gpu 1.21+: loads CUDA and cuDNN from the nvidia-* pip packages
    # (installed by bokuno[cuda]), so no system-wide CUDA install is needed.
    preload = getattr(ort, "preload_dlls", None)
    if preload:
        try:
            with contextlib.redirect_stdout(io.StringIO()):  # it prints every library it can't find
                preload()
        except Exception:
            pass  # a system CUDA may still be found; the session check below decides


def session(path: Path, threads: int | None = None, device: str = "cpu"):
    """An ONNX Runtime session on the CPU or an NVIDIA GPU.

    device: "cpu"; "cuda" (fails if the GPU can't be used); "auto" (GPU if usable, else CPU).
    """
    if device not in DEVICES:
        raise ValueError(f"device must be one of {', '.join(DEVICES)}, not {device!r}")
    ort = import_ort()
    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
    options.log_severity_level = 3

    if device == "cpu" or (device == "auto" and not cuda_compiled()):
        return ort.InferenceSession(str(path), sess_options=options, providers=[CPU])
    if not cuda_compiled():
        raise DeviceError(
            'This ONNX Runtime has no CUDA support. Install the NVIDIA build: pip install "bokuno[cuda]" '
            "(after pip uninstall onnxruntime)"
        )
    _preload_cuda(ort)
    # Without a usable GPU, ONNX Runtime logs pages of library errors while falling back.
    # Our own check below reports it in one line instead.
    if hasattr(ort, "set_default_logger_severity"):
        ort.set_default_logger_severity(4)
    try:
        sess = ort.InferenceSession(str(path), sess_options=options, providers=[(CUDA, CUDA_OPTIONS), CPU])
    except Exception as e:
        if device == "cuda":
            raise DeviceError(f"Can't use the NVIDIA GPU: {e}") from e
        return ort.InferenceSession(str(path), sess_options=options, providers=[CPU])
    # ONNX Runtime falls back to the CPU quietly when CUDA, cuDNN or the GPU is missing.
    if sess.get_providers()[0] != CUDA:
        if device == "cuda":
            raise DeviceError(
                "Can't use the NVIDIA GPU: ONNX Runtime fell back to the CPU "
                "(no NVIDIA GPU, driver too old, or CUDA / cuDNN libraries not found)"
            )
        return ort.InferenceSession(str(path), sess_options=options, providers=[CPU])
    return sess


def session_device(sess) -> str:
    return "cuda" if sess.get_providers()[0] == CUDA else "cpu"
