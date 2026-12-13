"""Volumes: a folder of page images in, <folder>.mokuro beside it out.

Same file layout as mokuro, so readers and tools that know mokuro's output accept it:
  <title>/<volume>/            page images (searched recursively)
  <title>/<volume>.mokuro      the result
  <title>/_ocr_bokuno/<volume>/*.json  one file per page, used to resume

The page files are not in mokuro's _ocr folder: mokuro reuses whatever page files it
finds there, so a volume started with one engine and finished with the other would mix both.
"""

from __future__ import annotations

import json
import os
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
from typing import Callable

from natsort import natsorted

from . import __version__, models

CACHE_DIR = "_ocr_bokuno"

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
ENGINE_ID = "bokuno"

# The viewer shows text between these sizes, as mokuro's viewer does. The .mokuro says the
# same, so readers that use font_size get the size the viewer shows. The detected size stays
# in font_size_raw: the viewer's white margin needs it to cover the original text.
MIN_FONT_SIZE = 12
MAX_FONT_SIZE = 32


def engine_info() -> dict:
    """Stamped on the .mokuro and on every page file, so it's clear what made them."""
    return {
        "id": ENGINE_ID,
        "generator": f"bokuno {__version__}",
        "model": models.REPO_ID,
        "model_version": models.MODEL_VERSION,
        "model_revision": models.REVISION,
    }


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump_text(text: str, path: Path) -> None:
    """Writes to a temporary file first, so an interrupted run never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def dump_json(obj, path: Path) -> None:
    dump_text(json.dumps(obj, ensure_ascii=False), path)


def _clamp_font_size(size: int) -> int:
    return min(MAX_FONT_SIZE, max(MIN_FONT_SIZE, size))


def _output_block(block: dict) -> dict:
    """A block as the .mokuro shows it: font_size clamped, the detected size kept for the viewer."""
    block = dict(block)
    size = block.get("font_size")
    if size is not None:
        block["font_size"] = _clamp_font_size(size)
        block["font_size_raw"] = size
    return block


def _output_page(page: dict, image_rel: Path) -> dict:
    page = dict(page)
    page["img_path"] = image_rel.as_posix()
    page["blocks"] = [_output_block(block) for block in page.get("blocks", [])]
    return page


class Volume:
    def __init__(self, path: str | os.PathLike):
        self.path = Path(path).resolve()
        if not self.path.is_dir():
            raise NotADirectoryError(f"Not a folder: {self.path}")
        self.name = self.path.name
        self.title_path = self.path.parent
        self.path_mokuro = self.title_path / f"{self.name}.mokuro"
        self.path_html = self.title_path / f"{self.name}.html"
        self.path_ocr = self.title_path / CACHE_DIR / self.name

    def image_paths(self) -> list[Path]:
        """Page images relative to the volume folder, in natural order."""
        return natsorted(
            p.relative_to(self.path)
            for p in self.path.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )

    def page_json_path(self, image_rel: Path) -> Path:
        return (self.path_ocr / image_rel).with_suffix(".json")

    def load_page(self, image_rel: Path) -> dict | None:
        """A finished page from an earlier run, if it was made by this engine and model."""
        try:
            page = load_json(self.page_json_path(image_rel))
        except (FileNotFoundError, ValueError, UnicodeDecodeError):
            return None
        engine = page.get("ocr_engine") or {}
        if engine.get("id") != ENGINE_ID or engine.get("model_revision") != models.REVISION:
            return None  # mokuro's pages, or another model's: redo rather than mix
        return page

    def uuids(self) -> tuple[str, str]:
        """(title_uuid, volume_uuid). Reuses an existing .mokuro's volume uuid, and the
        title uuid shared by the other volumes of the title. Other files are never changed."""
        volume_uuid = None
        if self.path_mokuro.is_file():
            try:
                volume_uuid = load_json(self.path_mokuro).get("volume_uuid")
            except (ValueError, UnicodeDecodeError):
                pass
        title_uuids = set()
        for other in self.title_path.glob("*.mokuro"):
            try:
                value = load_json(other).get("title_uuid")
            except (ValueError, UnicodeDecodeError, OSError):
                continue
            if value:
                title_uuids.add(value)
        title_uuid = title_uuids.pop() if len(title_uuids) == 1 else str(uuid.uuid4())
        return title_uuid, volume_uuid or str(uuid.uuid4())


ProgressCallback = Callable[[int, int], None]

# Parallel processing: each worker process holds its own models and reads whole pages.
_worker_ocr = None


def _exit_with_parent() -> None:
    """A worker blocks on its task queue, which its siblings keep open, so it would outlive a killed
    parent with its models loaded. This ends it as soon as the parent is gone, even mid-page."""
    import threading
    from multiprocessing import parent_process
    from multiprocessing.connection import wait as wait_for

    parent = parent_process()
    if parent is None:
        return

    def watch() -> None:
        wait_for([parent.sentinel])
        os._exit(0)

    threading.Thread(target=watch, daemon=True, name="exit-with-parent").start()


def _start_worker(model_dir, threads, batch_size, device) -> None:
    global _worker_ocr
    from .page import PageOcr

    _exit_with_parent()
    _worker_ocr = PageOcr(model_dir, threads, batch_size, device)


def _read_page(path: str) -> dict:
    return _worker_ocr(path)


def threads_per_worker(workers: int) -> int:
    """Splits the CPU between the workers, so together they don't oversubscribe it."""
    return max(1, (os.cpu_count() or 1) // workers)


class Bokuno:
    """Loads the models once; process any number of volumes with it. Use as a context manager,
    or call close(), when using several workers."""

    def __init__(
        self,
        model_dir=None,
        threads: int | None = None,
        batch_size: int | None = None,
        device: str = "auto",
        workers: int = 1,
    ):
        """device: "auto" (NVIDIA GPU if usable, else CPU), "cpu" or "cuda" (error if unusable).

        workers: pages read at the same time, each in its own process with its own models (a few
        hundred MB of memory each). Meant for the CPU: the models are small and one page doesn't
        keep every core busy. threads is then per worker (default: the CPU split between them).
        """
        if device not in models.DEVICES:
            raise ValueError(f"device must be one of {', '.join(models.DEVICES)}, not {device!r}")
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.model_dir = model_dir
        self.threads = threads
        self.batch_size = batch_size
        self.device = device
        self.workers = workers
        self._ocr = None
        self._pool: ProcessPoolExecutor | None = None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Stops the worker processes. They also end by themselves when this process ends."""
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def _workers_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            threads = self.threads or threads_per_worker(self.workers)
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers,
                # Not fork: ONNX Runtime's threads don't survive it.
                mp_context=get_context("spawn"),
                initializer=_start_worker,
                initargs=(self.model_dir, threads, self.batch_size, self.device),
            )
        return self._pool

    @property
    def ocr(self):
        if self._ocr is None:
            from .page import PageOcr  # needs the OCR packages; viewers and file handling don't

            self._ocr = PageOcr(self.model_dir, self.threads, self.batch_size, self.device)
        return self._ocr

    def process_volume(
        self,
        path: str | os.PathLike,
        force: bool = False,
        ignore_errors: bool = False,
        progress: ProgressCallback | None = None,
        html: bool = False,
    ) -> Path | None:
        """OCRs every page not done yet, then writes <volume>.mokuro.

        html: also write <volume>.html, the viewer. For a volume already done, it is
        written from the existing .mokuro if missing, without loading the models.

        Returns the .mokuro path, or None if it already existed (pass force=True to redo).
        """
        volume = Volume(path)
        if volume.path_mokuro.exists() and not force:
            if html and not volume.path_html.exists():
                write_html(volume.path)
            return None
        images = volume.image_paths()
        engine = engine_info()
        found: dict[int, dict] = {}
        done = 0

        def report() -> None:
            nonlocal done
            done += 1
            if progress:
                progress(done, len(images))

        def finished(index: int, page: dict) -> None:
            page["ocr_engine"] = engine
            out = volume.page_json_path(images[index])
            out.parent.mkdir(parents=True, exist_ok=True)
            dump_json(page, out)
            found[index] = page

        todo = []
        for index, image_rel in enumerate(images):
            page = None if force else volume.load_page(image_rel)
            if page is None:
                todo.append(index)
            else:
                found[index] = page
                report()

        if self.workers > 1 and len(todo) > 1:
            self._read_in_parallel(volume, images, todo, finished, report, ignore_errors)
        else:
            for index in todo:
                try:
                    finished(index, self.ocr(volume.path / images[index]))
                except Exception:
                    if not ignore_errors:
                        raise
                report()

        pages = []
        for index, image_rel in enumerate(images):
            if index in found:
                pages.append(_output_page(found[index], image_rel))

        title_uuid, volume_uuid = volume.uuids()
        result = {
            "version": __version__,
            "title": volume.title_path.name,
            "title_uuid": title_uuid,
            "volume": volume.name,
            "volume_uuid": volume_uuid,
            "ocr_engine": engine,
            "pages": pages,
        }
        dump_json(result, volume.path_mokuro)
        if html:
            write_html(volume.path)
        return volume.path_mokuro


    def _read_in_parallel(self, volume, images, todo, finished, report, ignore_errors) -> None:
        """Pages are written as they finish, in any order; the .mokuro keeps page order."""
        pool = self._workers_pool()
        futures = {pool.submit(_read_page, str(volume.path / images[i])): i for i in todo}
        pending = set(futures)
        try:
            while pending:
                ready, pending = wait(pending, return_when=FIRST_COMPLETED)  # save each page as soon as it is done
                for future in ready:
                    try:
                        page = future.result()
                    except Exception:
                        if not ignore_errors:
                            raise
                    else:
                        finished(futures[future], page)
                    report()
        except BaseException:
            for future in pending:
                future.cancel()
            if any(f.exception() is not None for f in futures if f.done() and not f.cancelled()):
                # A worker that died (out of memory, killed) breaks the pool: start a new one next time.
                self.close()
            raise


def write_html(volume_dir) -> Path:
    from .html import write_html as write

    return write(volume_dir)
