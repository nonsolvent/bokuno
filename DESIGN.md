# bokuno design decisions

Each decision: what, why, and what would change it. Numbers in `code` are constants in the source.

## Goal and scope

1. **Goal: fast, light OCR for mokuro's readers.** Same input (a folder of page images) and same
   output format (`<folder>.mokuro`) as mokuro, but quicker on a CPU and a small install.
   Exact text parity with mokuro is *not* a goal: it is a different model.
2. **No mokuro code, no mokuro dependency.** mokuro's package pulls in torch. Only its output format
   and file layout are matched, written from scratch. This also leaves the licence free (Apache-2.0).
3. **Own HTML viewer, only with `--html`** (`html.py`, written for bokuno, no mokuro code, no
   About text). Using mokuro's generator would mean installing mokuro wherever bokuno runs
   (Colab, other users), and its code is GPL. One file: script, styles and text inside, images
   linked as `<volume folder>/<page>`, so the `.html` stays beside the folder. `--html` on a volume
   already done writes just the html, without loading the models. Features: page turns
   (←/→, click the left/right third), two-page view with optional lone cover, zoom and pan,
   text hidden until hovered or tapped, a toggle to show all text (box outlines are never drawn), settings and
   page kept per volume in localStorage.
4. **Folders only.** No `.zip`/`.cbz` input yet (mokuro has it). Easy to add later.

## Model and runtime

5. **Model: `Kellenok/PP-OCRv6_manga`, both stages.** DBNet line detector (1.8 MB) + SVTR-CTC
   recognizer (21 MB) + dict. Apache-2.0. Chosen over comic-text-detector + PP-OCR recognizer
   because the detector was the slow half: comic-text-detector took 2.3 s/page on the owner's
   CPU against 0.2–0.3 s for this one, and it is 23 MB instead of ~95 MB.
6. **Pinned to v0.3 by commit hash** (`models.REVISION`), not by tag or `main`: a moved tag or a
   new upload can't silently change results. Updating the model is a code change.
7. **fp32 ONNX files, not the fp16 ones.** Only 23 MB anyway, and ONNX Runtime on a CPU runs fp32
   natively; fp16 would be converted on every run. Author: fp16 differs by 0.02 pp CER. Measure
   before switching.
8. **ONNX Runtime.** Small wheel, same on Linux, Windows and macOS (Intel too). Not OpenVINO (the
   author's example): bigger and Intel-centred.
8a. **NVIDIA through ONNX Runtime's CUDA provider** (owner's request), `device` / `--device`:
   `auto` (default: GPU if usable, else CPU), `cpu`, `cuda` (error if the GPU can't be used).
   Not TensorRT: a bigger install, slow start, and it rebuilds its plan for every new input shape,
   which every line width is. Not DirectML: Windows only, not NVIDIA's own stack (a possible extra
   for AMD/Intel on Windows later).
   - **Install extras, pick one:** `bokuno[cpu]` (`onnxruntime`) or `bokuno[cuda]`
     (`onnxruntime-gpu[cuda,cudnn]`, which brings CUDA 13 and cuDNN 9 as pip packages: only the
     NVIDIA driver is needed). CUDA 13 means driver 580 or newer and a Turing GPU or newer
     (GTX 16xx / RTX 20xx and later, T4); GTX 10xx and older are not supported. Download as of
     onnxruntime-gpu 1.32: about 1.5 GB on Linux (251 MB runtime, cuDNN 498, cuBLAS 401, cuFFT
     166, cuRAND 77, NVRTC 59, ...), 1.3 GB on Windows. Users get it from PyPI, not from us. Both install the same `onnxruntime` module and break each other,
     so neither is a plain dependency (rembg's pattern). Plain `bokuno` without an extra fails at
     model load with the install command.
   - ONNX Runtime falls back to the CPU *quietly* when CUDA, cuDNN or the GPU is missing, so the
     session's actual provider is checked: `auto` then uses the CPU, `cuda` raises.
   - Both models run on the same device: the recognizer follows wherever the detector ended up.
   - cuDNN algorithm search is `HEURISTIC`: the default `EXHAUSTIVE` would re-tune for every new
     line width.
   - On the GPU: batches of `CUDA_BATCH_SIZE 32` lines, widths rounded up to `CUDA_WIDTH_STEP 64`
     so fewer shapes are planned. The CPU path is unchanged (no rounding), so CPU output doesn't move.
   - **Untested on a real GPU** (none here). Expected gain is modest: about 0.5 s/page on the CPU
     already, and image loading and layout stay on the CPU. GPU text may differ from CPU text in
     rare cases (float rounding); resume doesn't distinguish them.
9. **No language model.** The repo's optional LM is marked experimental and not recommended.
10. **Downloads through `huggingface_hub`** into its normal cache, only the 3 files needed.
    `model_dir` lets an app ship or pre-download the files instead.

## Detection (`detect.py`)

11. **Author's recommended settings**: long side `960`, `THRESH 0.15`, `BOX_THRESH 0.25`,
    `UNCLIP_RATIO 1.5`. The README says 1.5, the example script 1.4; the README wins.
12. **Lines are rotated rectangles** (`minAreaRect` of the expanded contour), corners in mokuro's
    order (top-left, top-right, bottom-right, bottom-left). The author's example crops axis-aligned
    boxes instead; a rotated box crops slanted text without its neighbours.
13. **Vertical = long axis more than 45° from horizontal.** Known limit (the model's too): text
    tilted past 45° is taken for the other orientation.

## Recognition (`recognize.py`)

14. **Crops are warped upright from the rotated box; vertical lines turned 90° counter-clockwise**
    (column top on the left), as in the author's example. mokuro turns them clockwise for
    manga-ocr; that would be wrong here.
15. **Batches of `BATCH_SIZE 8` lines, sorted by width,** padded with 0 after normalisation (mid
    grey), as PaddleOCR pads. Untuned: measure on real pages.
16. **Greedy CTC decoding.** Line score = mean probability of the kept characters.
17. **manga-ocr's text clean-up, rewritten:** whitespace removed, `…` → `...`, runs of `・`/`.`
    → dots, half-width → full-width (`．．．`). Text then looks like mokuro's and searches/dictionary
    lookups in readers behave the same.

## Layout (`layout.py`)

The model gives lines; `.mokuro` needs blocks (about one per bubble). All thresholds are in line
thicknesses so they work at any resolution. **These are first guesses, tuned on 2 generated pages
only; real pages will change them.**

18. **Noise:** a line with no text, or ≤ `SHORT_TEXT 1` character read below `MIN_TEXT_SCORE 0.5`,
    is dropped.
19. **Furigana is dropped:** a kana-only line thinner than `FURIGANA_MAX_RATIO 0.62` of a
    neighbouring line, within `FURIGANA_MAX_GAP 0.5`, right of vertical text or above horizontal
    text. mokuro doesn't separate furigana; readers show it mixed into the text, which breaks
    lookups. Dropping loses the reading aid; keeping it as data is possible later (mokuro's format
    has no field for it).
20. **Grouping:** two lines join when they have the same orientation, thicknesses within
    `MAX_THICKNESS_RATIO 1.5`, a gap across the text ≤ `MAX_GAP 1.0` thickness, and they overlap
    along the text by ≥ `MIN_OVERLAP 0.3` of the shorter line or start within
    `MAX_START_SHIFT 1.5` thicknesses. Blocks are the connected groups (union-find).
21. **Order inside a block:** vertical columns right to left, horizontal rows top to bottom.
22. **Order of blocks:** bands of `ORDER_BAND 1/8` page height, top to bottom, right to left inside
    a band. Crude: no panel detection. Readers mostly don't depend on block order.
23. **`font_size` = median line thickness × `FONT_SCALE 1.1`** (int), capped at `MAX_FONT_SIZE 40`
    in the `.mokuro` (`lines.py`). Only big text is capped (sound effects would cover the dialogue
    around them); small text keeps its size (owner's choice). `font_size_raw` keeps the detected
    size for the viewer's white margin, which has to cover the original text. Our boxes are
    tighter than comic-text-detector's; 1.1 matched mokuro's values on the sample pages.
23a. **Lines are written upright, and the viewer draws them as readers do** (`lines.py`). Mokuro
    Reader (its default font mode) ignores `font_size` when a block has `lines_coords`: it puts
    each line on its quad, sizes it from the character step along the quad (never more than the
    quad is thick, one size per balloon) and turns a tilted quad. So the `.mokuro` gets each line
    as an upright rectangle (same centre, length and thickness), thickness capped at
    `MAX_FONT_SIZE`: no diagonal text, and the cap holds there too. The viewer lays lines out from
    the same rectangles with the same rules (`layout_block`: insets of the first and last glyph,
    one step per balloon, one size per balloon, letter spacing to the step, `...` shown as `…`),
    written for bokuno, not copied (the reader is GPL). The page cache keeps the detected quads.
    Checked in the real reader (v1.12.2), imported through its upload dialog: every line the
    same size and upright in both, characters within 2 px (mokuromanager's
    `backend/tests/reader_parity`).

23b. **Smaller letters lie on top** (owner's rule). Where boxes overlap, the viewer draws blocks
    with larger letters first, so dialogue stays readable and clickable over the sound effect
    around it. A block's largest letters decide (`largest_letters`: a balloon may mix sizes),
    measured on its lines before the cap (where the quads are capped, `font_size_raw` tells big
    text apart); equal letters, the larger box below. It used to be box size alone.

## Output and files (`volume.py`)

24. **mokuro's layout for the output:** `<title>/<vol>.mokuro`. **The page cache is not mokuro's**:
    `<title>/_ocr_bokuno/<vol>/<page>.json`. mokuro reuses any page file in its `_ocr` folder, so a
    volume cancelled under one engine and finished under the other would mix both. Images are
    found recursively (`.jpg .jpeg .png .webp`), natural sort via `natsort` (the library
    mokuro uses, so page order matches).
25. **`version` fields carry bokuno's own version** (`0.1.0`), not mokuro's: the files are not
    mokuro's output (owner's decision). **Open:** check that Mokuro Reader doesn't reject or
    misread a version it doesn't know.
26. **`ocr_engine` block** on the `.mokuro` and each page file: engine id, bokuno version, model repo,
    version and revision. Extra keys are ignored by readers (check with Mokuro Reader).
27. **Resume:** finished page files are reused only if their `ocr_engine` says bokuno with the same
    model revision; others (another model version) are redone, never mixed in.
27a. **Lazy imports:** `import bokuno`, `bokuno.volume` and `bokuno.html` need only the standard
    library and natsort; the OCR packages load with the first page. An app can write viewers
    without the OCR install (mokuromanager does, from the wheel).
28. **Existing `.mokuro` → volume skipped** unless `force`. Like mokuro.
29. **UUIDs:** an existing `.mokuro`'s `volume_uuid` is kept (readers keep progress by it); the
    `title_uuid` is taken from the title's other `.mokuro` files when they agree, else new.
    Unlike mokuro, other volumes' files are never rewritten.
30. **Atomic writes** (temporary file + rename), so a killed run leaves no half-written JSON.
    Cancelling = killing the process is safe and resumes.

## Parallel pages

32a. **`workers` / `--workers N`** (default 1): N spawned processes, each with its own models,
    read whole pages; the main process writes each page file as soon as it arrives and keeps page
    order in the `.mokuro`. Output is identical to one process. Threads per worker default to the
    logical CPUs divided by N. Processes, not threads: the Python parts of a page (crops, DB
    post-processing, layout) would otherwise run one at a time. `spawn`, not `fork`: ONNX
    Runtime's thread pools don't survive a fork. Each worker watches its parent and exits when it
    is gone (killed, crashed): the task queue alone wouldn't end it, as its siblings keep it open.
    Finished pages are kept.
    Measured on the owner's Ryzen 5675U (6 cores, 12 threads), 24 sparse sample pages including
    start-up: 1 worker 15.1 s, 2: 10.7, 3: 9.6, 4: 9.0, 6: 9.3. Real pages with more text may
    differ. Each worker holds a few hundred MB. Meant for the CPU; on a GPU each worker would
    take its own share of the GPU.

## API

31. `bokuno PATH... [--parent-dir] [--force] [--ignore-errors] [--threads N] [--model-dir DIR]`.
32. Python: `Bokuno(...).process_volume(path, progress=cb)` (models loaded once, lazily) and
    `PageOcr()(image_path) -> page dict`.

## Open questions

- Mokuro Reader: an unknown `version` and extra keys (25, 26).
- Layout thresholds on real manga pages, especially multi-column bubbles, narration boxes,
  sound effects, and furigana.
- Batch size and thread count on the owner's CPU.
- Licence of the training data: PP-OCRv6_manga reportedly also trained on AnimeText
  (CC BY-NC-SA). Mention in the README.
