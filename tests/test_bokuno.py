import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from bokuno import layout, lines, models
from bokuno.detect import make_line, order_quad
from bokuno.recognize import ctc_decode, postprocess_text
from bokuno.volume import Bokuno, Volume

SAMPLE = Path(__file__).resolve().parent / "sample"


def vline(x0, y0, x1, y1, text="テキスト", score=1.0):
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    line = make_line(quad, 0.9)
    line.quad = order_quad(quad, line.vertical)
    line.text, line.text_score = text, score
    return line


def test_text_cleanup_matches_manga_ocr():
    assert postprocess_text("静かに しよう…") == "静かにしよう．．．"
    assert postprocess_text("A1!") == "Ａ１！"
    assert postprocess_text("ｶﾞﾝﾊﾞﾚ") == "ガンバレ"
    assert postprocess_text("え・・・") == "え．．．"


def test_ctc_merges_repeats_and_drops_blanks():
    vocab = ["<blank>", "あ", "い", " "]
    steps = [1, 1, 0, 1, 2, 2, 0]
    probs = np.eye(4, dtype=np.float32)[steps]
    assert ctc_decode(probs, vocab) == ("ああい", 1.0)


def test_columns_of_one_bubble_group_right_to_left():
    right = vline(760, 120, 808, 380, "今日はとても")
    left = vline(705, 120, 755, 420, "いい天気ですね")
    far = vline(230, 260, 280, 600, "どこへ")
    blocks = layout.layout([left, far, right], page_height=1420)
    texts = sorted([b.lines[0].text for b in blocks])
    assert len(blocks) == 2
    two = next(b for b in blocks if len(b.lines) == 2)
    assert [l.text for l in two.lines] == ["今日はとても", "いい天気ですね"]
    assert two.vertical
    assert "どこへ" in texts


def test_furigana_right_of_a_column_is_dropped():
    main = vline(700, 100, 750, 400, "漢字を読む")
    ruby = vline(752, 110, 768, 160, "かんじ")
    blocks = layout.layout([main, ruby], page_height=1000)
    assert [[l.text for l in b.lines] for b in blocks] == [["漢字を読む"]]


def test_unsure_single_character_is_dropped():
    noise = vline(10, 10, 40, 40, "口", score=0.3)
    keep = vline(700, 100, 750, 400, "本文", score=0.9)
    assert [b.lines[0].text for b in layout.layout([noise, keep], 1000)] == ["本文"]


class FakeOcr:
    calls = 0

    def __call__(self, path):
        FakeOcr.calls += 1
        return {"version": "0.2.2", "img_width": 10, "img_height": 10, "blocks": []}


def make_volume(tmp_path, pages=("2.png", "10.png", "1.png")):
    vol = tmp_path / "Title" / "Vol 1"
    vol.mkdir(parents=True)
    for name in pages:
        (vol / name).write_bytes(b"x")
    return vol


def test_volume_writes_mokuro_layout_and_resumes(tmp_path):
    vol = make_volume(tmp_path)
    engine = Bokuno()
    engine._ocr = FakeOcr()
    FakeOcr.calls = 0
    out = engine.process_volume(vol)
    assert out == vol.parent / "Vol 1.mokuro"
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [p["img_path"] for p in data["pages"]] == ["1.png", "2.png", "10.png"]
    assert data["title"] == "Title" and data["volume"] == "Vol 1"
    assert data["ocr_engine"]["model_revision"] == models.REVISION
    assert (vol.parent / "_ocr_bokuno" / "Vol 1" / "10.json").is_file()
    assert not (vol.parent / "_ocr").exists()  # mokuro's folder stays untouched
    assert FakeOcr.calls == 3

    assert engine.process_volume(vol) is None  # done: skipped
    out.unlink()
    engine.process_volume(vol)  # page files reused
    assert FakeOcr.calls == 3
    assert json.loads(out.read_text(encoding="utf-8"))["volume_uuid"] != data["volume_uuid"]


def test_mokuro_has_upright_line_rectangles_and_caps_only_big_text(tmp_path):
    vol = make_volume(tmp_path, pages=("1.png",))
    # A column tilted by about 10 degrees, 30 px thick; a 60 px thick one; a small one.
    tilted = [[110, 100], [140, 105], [123, 400], [93, 395]]
    big = [[200, 100], [260, 100], [260, 400], [200, 400]]
    small = [[300, 100], [310, 100], [310, 140], [300, 140]]

    class SizedOcr:
        def __call__(self, path):
            return {
                "version": "0.1.0", "img_width": 500, "img_height": 500,
                "blocks": [
                    {"box": [93, 100, 140, 400], "vertical": True, "font_size": 33,
                     "lines_coords": [tilted], "lines": ["傾いた"]},
                    {"box": [200, 100, 260, 400], "vertical": True, "font_size": 66,
                     "lines_coords": [big], "lines": ["大きい"]},
                    {"box": [300, 100, 310, 140], "vertical": True, "font_size": 8,
                     "lines_coords": [small], "lines": ["小"]},
                ],
            }

    engine = Bokuno()
    engine._ocr = SizedOcr()
    out = engine.process_volume(vol)
    blocks = json.loads(out.read_text(encoding="utf-8"))["pages"][0]["blocks"]
    assert [b["font_size"] for b in blocks] == [33, lines.MAX_FONT_SIZE, 8]  # only big text is capped
    assert [b["font_size_raw"] for b in blocks] == [33, 66, 8]
    for block in blocks:
        (quad,) = block["lines_coords"]
        xs, ys = {p[0] for p in quad}, {p[1] for p in quad}
        assert len(xs) == 2 and len(ys) == 2  # upright: no tilt for readers to draw
    (t,), (g,), (m,) = (b["lines_coords"] for b in blocks)
    # Same centre, length and thickness as the tilted one.
    assert t[2][0] - t[0][0] == pytest.approx(30.4, abs=0.2) and t[2][1] - t[0][1] == pytest.approx(295.5, abs=0.2)
    assert (t[0][0] + t[2][0]) / 2 == pytest.approx(116.5) and (t[0][1] + t[2][1]) / 2 == pytest.approx(250)
    # Too thick: as thick as the cap, about its centre; the length stays.
    assert g == [[210, 100], [250, 100], [250, 400], [210, 400]]
    assert m == small
    # The page cache keeps what the OCR read: resuming writes the same .mokuro.
    cache = json.loads((vol.parent / "_ocr_bokuno" / vol.name / "1.json").read_text(encoding="utf-8"))
    assert cache["blocks"][0]["lines_coords"] == [tilted] and cache["blocks"][1]["font_size"] == 66
    first = out.read_text(encoding="utf-8")
    out.unlink()
    engine.process_volume(vol)
    assert json.loads(out.read_text(encoding="utf-8"))["pages"] == json.loads(first)["pages"]


def test_upright_rectangles_are_kept_as_they_are():
    quad = [[10, 20], [40, 20], [40, 300], [10, 300]]
    assert lines.upright_quad(quad, vertical=True) == quad
    flat = [[10, 20], [300, 20], [300, 50], [10, 50]]
    assert lines.upright_quad(flat, vertical=False) == flat


def test_lines_of_a_balloon_share_the_size_their_step_and_thickness_give():
    # Three columns of 5 characters, 150 px long and about 30 px thick: a 30 px step.
    columns = [[[x, 100], [x + w, 100], [x + w, 250], [x, 250]] for x, w in ((300, 30), (260, 31), (220, 29))]
    block = {"box": [220, 100, 330, 250], "vertical": True, "lines_coords": columns,
             "lines": ["あいうえお", "かきくけこ", "漢字の言葉"]}
    placed = lines.layout_block(block)
    sizes = {p["fs"] for p in placed}
    assert len(sizes) == 1 and 29 <= sizes.pop() <= 31.5
    for p, quad in zip(placed, columns):
        centre = (quad[0][0] + quad[1][0]) / 2 - 220
        assert p["x"] + p["fs"] / 2 == pytest.approx(centre, abs=0.1)  # centred across the column
        assert abs(p["y"]) < 0.2 * p["fs"]  # starts at the column's top, less the first glyph's empty edge
    # Spread-out text (a title): glyphs as big as the rectangle is thick, the rest is spacing.
    title = {"box": [0, 0, 30, 300], "vertical": True, "lines_coords": [[[0, 0], [30, 0], [30, 90], [0, 90]]],
             "lines": ["題名"]}
    (p,) = lines.layout_block(title)
    assert p["fs"] == pytest.approx(30, abs=0.5) and p["ls"] == pytest.approx(33, abs=0.5)  # step 63 = 30 + (90 - 1.9 * 30)
    # Spread wider than 1.5 characters: the text and its rectangle disagree, and the line is drawn
    # unspread, as Mokuro Reader does.
    title["lines_coords"] = [[[0, 0], [30, 0], [30, 300], [0, 300]]]
    (p,) = lines.layout_block(title)
    assert p["fs"] == pytest.approx(30, abs=0.5) and p["ls"] == 0
    # Nothing to place on: the viewer falls back to the block.
    assert lines.layout_block({"box": [0, 0, 1, 1], "vertical": True, "lines": ["a"]}) is None


def test_pages_without_our_stamp_are_redone(tmp_path):
    vol = make_volume(tmp_path, pages=("1.png",))
    cache = vol.parent / "_ocr_bokuno" / "Vol 1"
    cache.mkdir(parents=True)
    (cache / "1.json").write_text('{"version": "0.2.2", "blocks": []}', encoding="utf-8")
    assert Volume(vol).load_page(Path("1.png")) is None


def test_existing_uuids_are_kept(tmp_path):
    vol = make_volume(tmp_path, pages=("1.png",))
    (vol.parent / "Vol 0.mokuro").write_text('{"title_uuid": "T"}', encoding="utf-8")
    (vol.parent / "Vol 1.mokuro").write_text('{"title_uuid": "T", "volume_uuid": "V"}', encoding="utf-8")
    engine = Bokuno()
    engine._ocr = FakeOcr()
    data = json.loads(engine.process_volume(vol, force=True).read_text(encoding="utf-8"))
    assert (data["title_uuid"], data["volume_uuid"]) == ("T", "V")


def _models_cached():
    try:
        models.model_paths(download=False)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _models_cached(), reason="model files not downloaded")
@pytest.mark.skipif(not SAMPLE.is_dir(), reason="sample pages missing")
def test_sample_pages_read_like_mokuro(tmp_path):
    vol = tmp_path / "Sample" / "巻 1"
    shutil.copytree(SAMPLE / "pages", vol)
    data = json.loads(Bokuno().process_volume(vol).read_text(encoding="utf-8"))
    expected = json.loads((SAMPLE / "expected.json").read_text(encoding="utf-8"))
    for ours, theirs in zip(data["pages"], expected):
        got = sorted(tuple(b["lines"]) for b in ours["blocks"])
        want = sorted(tuple(b["lines"]) for b in theirs["blocks"])
        assert got == want


def test_html_viewer_has_text_links_and_no_about(tmp_path):
    from bokuno.html import write_html

    vol = make_volume(tmp_path, pages=("p 1.png",))
    mokuro = {
        "volume": "Vol 1", "title": "Title", "volume_uuid": "V",
        "pages": [{"img_path": "sub/p 1.png", "img_width": 100, "img_height": 200, "blocks": [
            {"box": [1, 2, 30, 90], "vertical": True, "font_size": 20, "lines": ["</script>は", "テスト"]},
        ]}],
    }
    path = vol.parent / "Vol 1.mokuro"
    path.write_text(json.dumps(mokuro, ensure_ascii=False), encoding="utf-8")
    out = write_html(vol)
    assert out == vol.parent / "Vol 1.html"
    text = out.read_text(encoding="utf-8")
    assert "Vol%201/sub/p%201.png" in text
    assert "<\\/script>は" in text and text.count("</script>") == 2
    assert "mokuro" not in text.lower() and "about" not in text.lower()
    data = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    assert data["pages"][0]["blocks"][0]["lines"] == ["</script>は", "テスト"]


def test_html_places_lines_like_the_mokuro_and_keeps_the_white_margin_from_the_detected_size(tmp_path):
    from bokuno.html import write_html

    vol = make_volume(tmp_path, pages=("p 1.png",))
    tilted = [[110, 100], [140, 105], [123, 400], [93, 395]]
    mokuro = {
        "volume": "Vol 1", "title": "Title", "volume_uuid": "V",
        "pages": [{"img_path": "p 1.png", "img_width": 500, "img_height": 500, "blocks": [
            {"box": [93, 100, 140, 400], "vertical": True, "font_size": 66, "font_size_raw": 66,
             "lines_coords": [tilted], "lines": ["大きい文字です"]},
            {"box": [40, 2, 60, 90], "vertical": True, "font_size": 46, "lines": ["古い"]},
        ]}],
    }
    path = vol.parent / "Vol 1.mokuro"
    path.write_text(json.dumps(mokuro, ensure_ascii=False), encoding="utf-8")
    text = write_html(vol).read_text(encoding="utf-8")
    data = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    first, old = data["pages"][0]["blocks"]
    # An older .mokuro with a tilted quad is placed as a new one would be: upright, capped.
    assert first["at"] == lines.layout_block(lines.output_block(mokuro["pages"][0]["blocks"][0]))
    assert first["at"][0]["fs"] <= lines.MAX_FONT_SIZE
    assert (first["fs"], first["fs_raw"]) == (40, 66)
    # No line rectangles: the block's size, capped, and the detected size for the margin.
    assert old["at"] is None and (old["fs"], old["fs_raw"]) == (40, 46)
    assert f"const MAX_FONT_SIZE = {lines.MAX_FONT_SIZE};" in text
    assert "0.11 * detected" in text


def test_html_flag_on_done_volume_skips_models(tmp_path):
    vol = make_volume(tmp_path, pages=("1.png",))
    engine = Bokuno()
    engine._ocr = FakeOcr()
    engine.process_volume(vol)
    assert not (vol.parent / "Vol 1.html").exists()
    engine._ocr = None  # would load the real models if touched
    assert engine.process_volume(vol, html=True) is None
    assert (vol.parent / "Vol 1.html").is_file()
    assert engine._ocr is None


class FakeSession:
    def __init__(self, path, sess_options=None, providers=()):
        names = [p[0] if isinstance(p, tuple) else p for p in providers]
        self.providers = names if FakeOrt.gpu_works else [n for n in names if n != models.CUDA]
        FakeOrt.made.append(names)

    def get_providers(self):
        return self.providers


class FakeOrt:
    """Stand-in for onnxruntime: CUDA build or not, GPU usable or not."""
    compiled = True
    gpu_works = True
    made = []
    SessionOptions = type("SessionOptions", (), {})
    InferenceSession = FakeSession

    @classmethod
    def get_available_providers(cls):
        return [models.CUDA, models.CPU] if cls.compiled else [models.CPU]


@pytest.fixture
def fake_ort(monkeypatch):
    FakeOrt.compiled, FakeOrt.gpu_works, FakeOrt.made = True, True, []
    monkeypatch.setattr(models, "import_ort", lambda: FakeOrt)
    return FakeOrt


def test_auto_uses_gpu_when_it_works(fake_ort):
    assert models.session_device(models.session(Path("m.onnx"), device="auto")) == "cuda"


@pytest.mark.parametrize("compiled", [True, False])
def test_auto_falls_back_to_cpu(fake_ort, compiled):
    fake_ort.compiled, fake_ort.gpu_works = compiled, False
    assert models.session_device(models.session(Path("m.onnx"), device="auto")) == "cpu"


@pytest.mark.parametrize("compiled", [True, False])
def test_cuda_fails_loudly_without_gpu(fake_ort, compiled):
    fake_ort.compiled, fake_ort.gpu_works = compiled, False
    with pytest.raises(models.DeviceError):
        models.session(Path("m.onnx"), device="cuda")


def test_cpu_never_touches_cuda(fake_ort):
    models.session(Path("m.onnx"), device="cpu")
    assert fake_ort.made == [[models.CPU]]


def test_bad_device_is_refused():
    with pytest.raises(ValueError):
        Bokuno(device="gpu")


def test_gpu_batches_round_width_up():
    from bokuno.recognize import Recognizer

    seen = []

    class Rec:
        def get_inputs(self):
            return [type("I", (), {"name": "x"})()]

        def run(self, _, feeds):
            seen.append(feeds["x"].shape)
            return [np.zeros((feeds["x"].shape[0], 5, 4), dtype=np.float32)]

    crops = [np.zeros((48, w, 3), dtype=np.uint8) for w in (100, 130)]
    Recognizer(Rec(), ["<blank>", "a", "b", " "], batch_size=8, width_step=64).read_crops(crops)
    assert seen == [(2, 3, 48, 192)]


@pytest.mark.skipif(not _models_cached(), reason="model files not downloaded")
@pytest.mark.skipif(not SAMPLE.is_dir(), reason="sample pages missing")
def test_workers_give_the_same_result_as_one_process(tmp_path):
    results = []
    for workers in (1, 2):
        vol = tmp_path / str(workers) / "S" / "V"
        vol.mkdir(parents=True)
        for i in range(3):
            for page in sorted((SAMPLE / "pages").iterdir()):
                shutil.copy(page, vol / f"{i}-{page.name}")
        progress = []
        with Bokuno(workers=workers) as engine:
            out = engine.process_volume(vol, progress=lambda done, total: progress.append((done, total)))
        assert progress[-1] == (6, 6) and len(progress) == 6
        assert len(list((vol.parent / "_ocr_bokuno" / "V").iterdir())) == 6
        pages = json.loads(out.read_text(encoding="utf-8"))["pages"]
        results.append([(p["img_path"], p["blocks"]) for p in pages])
    assert results[0] == results[1]
    assert [path for path, _ in results[0]] == ["0-001.png", "0-002.png", "1-001.png", "1-002.png", "2-001.png", "2-002.png"]


def test_a_failing_page_in_a_worker_is_reported_or_skipped(tmp_path):
    if not _models_cached():
        pytest.skip("model files not downloaded")
    vol = make_volume(tmp_path, pages=())
    shutil.copy(SAMPLE / "pages" / "001.png", vol / "1.png")
    (vol / "2.png").write_bytes(b"not an image")
    with Bokuno(workers=2) as engine:
        with pytest.raises(Exception, match="Can't read image"):
            engine.process_volume(vol)
        out = engine.process_volume(vol, ignore_errors=True)
    assert [p["img_path"] for p in json.loads(out.read_text(encoding="utf-8"))["pages"]] == ["1.png"]


@pytest.mark.skipif(not _models_cached() or not Path("/proc").is_dir(), reason="needs the models and /proc")
def test_page_workers_end_with_a_killed_parent(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time

    vol = tmp_path / "S" / "V"
    vol.mkdir(parents=True)
    for i in range(40):
        shutil.copy(SAMPLE / "pages" / "001.png", vol / f"{i:03d}.png")
    cache = tmp_path / "S" / "_ocr_bokuno" / "V"
    proc = subprocess.Popen([sys.executable, "-m", "bokuno", "--workers", "3", str(vol)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and not (cache.is_dir() and len(list(cache.iterdir())) >= 3):
        time.sleep(0.1)
    children = [int(p) for p in Path(f"/proc/{proc.pid}/task/{proc.pid}/children").read_text().split()]
    assert len(children) >= 3
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait()

    def alive():
        return [c for c in children if Path(f"/proc/{c}").exists() and Path(f"/proc/{c}/stat").read_text().split()[2] != "Z"]

    deadline = time.monotonic() + 5
    while alive() and time.monotonic() < deadline:
        time.sleep(0.1)
    left = alive()
    for pid in left:
        os.kill(pid, signal.SIGKILL)
    assert not left


def test_html_puts_smaller_letters_on_top_whatever_the_box_size():
    import re
    import subprocess

    from bokuno import html

    source = Path(html.__file__).read_text(encoding="utf-8")
    code = "\n".join(re.search(rf"^\s*(const {name} = .*;)$", source, re.M).group(1) for name in ("area", "letters", "order"))
    node = shutil.which("node")
    if not node:
        pytest.skip("no node")
    from bokuno.html import page_data

    col = lambda x, w, h: [[x, 0], [x + w, 0], [x + w, h], [x, h]]
    raw = [
        ("sfx", [0, 0, 90, 270], 90, ["ドドド"], [col(0, 90, 270)]),
        # A big box of 30 px letters with one 60 px line: its largest letters (60) decide.
        ("mixed", [100, 0, 400, 400], 30, ["あいう", "えおかきくけこさし"], [col(100, 60, 180), col(200, 30, 270)]),
        ("talk", [0, 0, 500, 500], 30, ["今日はとても"], [col(0, 30, 180)]),
        ("note", [0, 0, 30, 180], 30, ["今日はとても"], [col(0, 30, 180)]),
    ]
    page = {"img_path": "1.png", "img_width": 600, "img_height": 600, "blocks": [
        {"box": box, "vertical": True, "font_size": fs, "lines": text, "lines_coords": quads} for _, box, fs, text, quads in raw]}
    blocks = page_data({"pages": [page]}, "v")["pages"][0]["blocks"]
    for (name, *_), b in zip(raw, blocks):
        b["id"] = name
    script = code + f"\nconsole.log(JSON.stringify({json.dumps(blocks)}.sort(order).map((b) => b.id)));"
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == ["sfx", "mixed", "talk", "note"]  # drawn in this order: the last lies on top
