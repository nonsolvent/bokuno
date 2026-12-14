"""A one-file HTML viewer for a volume: page images with the OCR text laid over them.

Written for bokuno (no mokuro code). The page's script, styles and text are inside the file; the
images are not: they are linked as <volume folder>/<page>, so the .html must stay beside the
volume folder, which is where it is written.
"""

from __future__ import annotations

import html as html_lib
import json
import os
from pathlib import Path
from urllib.parse import quote

from .lines import MAX_FONT_SIZE, largest_letters, layout_block, output_block, shown
from .volume import dump_text, load_json


def page_data(mokuro: dict, volume_dir_name: str) -> dict:
    """The parts of a .mokuro the viewer needs, with image links relative to the html. Lines are
    placed here, by the rules readers of the .mokuro use (`lines.layout_block`); older files
    with tilted line quads get them upright first, as a new .mokuro has them."""
    pages = []
    for page in mokuro.get("pages", []):
        src = "/".join(quote(part) for part in [volume_dir_name, *page["img_path"].split("/")])
        blocks = []
        for b in page.get("blocks", []):
            letters = largest_letters(b)  # before the cap, for stacking
            b = output_block(b)
            blocks.append({
                "box": b["box"],
                "v": bool(b.get("vertical")),
                "fs": b.get("font_size") or 16,
                "fs_raw": b.get("font_size_raw") or b.get("font_size") or 16,
                "lines": [shown(line) for line in b.get("lines", [])],
                "at": layout_block(b),
                "big": round(letters, 1),
            })
        pages.append({"src": src, "w": page["img_width"], "h": page["img_height"], "blocks": blocks})
    return {"id": mokuro.get("volume_uuid") or volume_dir_name, "pages": pages}


def render(mokuro: dict, volume_dir_name: str) -> str:
    data = json.dumps(page_data(mokuro, volume_dir_name), ensure_ascii=False, separators=(",", ":"))
    data = data.replace("</", "<\\/")  # can't end the <script> early
    title = mokuro.get("volume") or volume_dir_name
    if mokuro.get("title") and mokuro.get("title") != title:
        title = f"{title} – {mokuro['title']}"
    text = TEMPLATE.replace("{{MAX_FONT_SIZE}}", str(MAX_FONT_SIZE)).replace("{{STORE}}", "bokuno:")
    return text.replace("{{TITLE}}", html_lib.escape(title)).replace("{{DATA}}", data)


def write_html(volume_dir: str | os.PathLike, mokuro_path: str | os.PathLike | None = None) -> Path:
    """Writes <volume>.html beside the volume folder, from <volume>.mokuro (or the given file)."""
    volume_dir = Path(volume_dir).resolve()
    mokuro_path = Path(mokuro_path) if mokuro_path else volume_dir.with_name(volume_dir.name + ".mokuro")
    out = volume_dir.with_name(volume_dir.name + ".html")
    dump_text(render(load_json(mokuro_path), volume_dir.name), out)
    return out


TEMPLATE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{TITLE}}</title>
<style>
:root { --bg: #1b1b1d; --bar: #2a2a2e; --fg: #e8e8ea; --muted: #9a9aa2; }
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: var(--bg); color: var(--fg); font-family: system-ui, sans-serif; overflow: hidden; }
#bar { position: fixed; inset: 0 0 auto 0; height: 40px; display: flex; gap: 6px; align-items: center; padding: 0 8px;
  background: var(--bar); z-index: 10; transition: transform .2s; font-size: 14px;
  overflow-x: auto; scrollbar-width: none; } /* a phone scrolls the bar sideways rather than cut off a button */
#bar::-webkit-scrollbar { display: none; }
#bar.hidden { transform: translateY(-100%); }
/* Brings the hidden bar back: a button in a corner, away from the text, invisible until pointed at (it still
   takes clicks and taps), so it never shows on a page someone looks at or prints. */
#showBar { position: fixed; top: 8px; right: 8px; z-index: 11; width: 34px; height: 34px; border-radius: 50%;
  border: 1px solid #44444a; background: var(--bar); color: var(--fg); font: inherit; font-size: 16px; cursor: pointer;
  opacity: 0; display: none; }
#showBar:hover, #showBar:focus-visible { opacity: 1; }
body.bar-hidden #showBar { display: block; }
@media print { #bar, #showBar { display: none !important; } }
#bar button { background: none; border: 1px solid #44444a; color: var(--fg); border-radius: 6px; height: 28px; padding: 0 10px; cursor: pointer; font: inherit;
  white-space: nowrap; flex: none; }
#bar > * { flex: none; }
#bar .gap { flex: 1 0 0; }
@media (max-width: 600px) {
  #bar { gap: 4px; padding: 0 4px; }
  #bar button { padding: 0 7px; }
  #bar input { width: 3.2em; }
}
#bar button[aria-pressed="true"] { background: #3d4a66; border-color: #5a6c94; }
#bar input { width: 4.5em; background: #1f1f22; color: var(--fg); border: 1px solid #44444a; border-radius: 6px; height: 28px; text-align: center; font: inherit; }
#bar .muted { color: var(--muted); }
#stage { position: absolute; inset: 0; overflow: hidden; touch-action: none; cursor: grab; }
#stage.dragging { cursor: grabbing; }
#spread { position: absolute; left: 0; top: 0; transform-origin: 0 0; display: flex; flex-direction: row-reverse; align-items: flex-start; }
.page { position: relative; background-size: 100% 100%; background-repeat: no-repeat; background-color: #fff; flex: none; }
/* A box is exactly the detected text: its hidden text is clipped, so a big sound effect can't spread an
   invisible area over the dialogue next to it. Hovered, opened or with all text shown, the text may spill out. */
.block { position: absolute; overflow: hidden; color: transparent; border: 1px solid transparent; cursor: text; line-height: 1.15;
  font-family: "Noto Sans JP", "Hiragino Sans", "Yu Gothic", "Meiryo", sans-serif; }
.block p { margin: 0; white-space: nowrap; }
/* Lines placed one by one (from the line rectangles): a line is exactly as thick as its font size. */
.block.placed { border: 0; }
.block.placed p { position: absolute; line-height: 1; font-kerning: none; }
.block.v { writing-mode: vertical-rl; }
.block:hover, .block.open, .show-text .block { overflow: visible; color: #000; background: rgba(255, 255, 255, .96); z-index: 2; }
/* The detector's boxes hug the letters. When the text shows, a white margin covers the edges of the original:
   0.11 font sizes along the text and 0.05 across it, the room a block detector's boxes have here. It
   takes no clicks, so the clickable area stays the box. */
.block::before { content: ""; position: absolute; z-index: -1; display: none; pointer-events: none;
  background: rgba(255, 255, 255, .96); inset: calc(-1 * var(--across)) calc(-1 * var(--along)); }
.block.v::before { inset: calc(-1 * var(--along)) calc(-1 * var(--across)); }
.block:hover::before, .block.open::before, .show-text .block::before { display: block; }
.block:hover p, .block.open p, .show-text .block p { background: rgba(255, 255, 255, .96); }
.block::selection, .block p::selection { background: #b3d4ff; }
</style>
</head>
<body>
<div id="bar">
  <button id="prev" title="Previous page (→)">‹</button>
  <input id="num" inputmode="numeric" aria-label="Page"><span class="muted" id="total"></span>
  <button id="next" title="Next page (←)">›</button>
  <span class="gap"></span>
  <button id="spreadBtn" aria-pressed="false" title="Two pages (D)">2 pages</button>
  <button id="coverBtn" aria-pressed="true" title="First page alone in two-page view (C)">Cover alone</button>
  <button id="textBtn" aria-pressed="false" title="Show all text (T)">Text</button>
  <button id="fullBtn" aria-pressed="false" title="Full screen (F)">Full screen</button>
  <button id="hideBtn" title="Hide this bar (H). The ☰ button in the corner or H brings it back.">Hide</button>
</div>
<button id="showBar" aria-label="Show the bar (H)" title="Show the bar (H)">☰</button>
<div id="stage"><div id="spread"></div></div>
<script id="data" type="application/json">{{DATA}}</script>
<script>
(() => {
  "use strict";
  const data = JSON.parse(document.getElementById("data").textContent);
  const pages = data.pages;
  const MAX_FONT_SIZE = {{MAX_FONT_SIZE}};
  const $ = (id) => document.getElementById(id);
  const stage = $("stage"), spread = $("spread"), bar = $("bar");
  const key = "{{STORE}}" + data.id; // the reading position, per volume

  const state = { page: 0, spread: false, cover: true, text: false, barHidden: false };
  try { Object.assign(state, JSON.parse(localStorage.getItem(key) || "{}")); } catch (e) {}
  const save = () => { try { localStorage.setItem(key, JSON.stringify(state)); } catch (e) {} };

  let view = { scale: 1, zoom: 1, x: 0, y: 0 };

  // Pages shown together: in two-page view, pairs (with the cover alone if chosen).
  function group(i) {
    if (!state.spread) return [i];
    const offset = state.cover ? 1 : 0;
    if (state.cover && i === 0) return [0];
    const first = i - ((i - offset) % 2 + 2) % 2;
    const g = [first];
    if (first + 1 < pages.length) g.push(first + 1);
    return g;
  }

  function blockEl(b, page) {
    const el = document.createElement("div");
    el.className = "block" + (b.v ? " v" : "");
    const [x0, y0, x1, y1] = b.box;
    el.style.top = y0 + "px";
    el.style.height = (y1 - y0) + "px";
    el.style.width = (x1 - x0) + "px";
    if (b.v) el.style.right = (page.w - x1) + "px"; // columns grow leftwards from the right edge
    else el.style.left = x0 + "px";
    el.style.fontSize = Math.min(MAX_FONT_SIZE, b.fs) + "px"; // never huge
    const detected = b.fs_raw || b.fs;
    el.style.setProperty("--along", (0.11 * detected).toFixed(1) + "px"); // white margin, from the detected size
    el.style.setProperty("--across", (0.05 * detected).toFixed(1) + "px");
    b.lines.forEach((line, i) => {
      const p = document.createElement("p");
      p.textContent = line;
      const at = b.at && b.at[i];
      if (at) { // each line on its own rectangle, at its own size and character step
        el.classList.add("placed");
        p.style.left = at.x + "px";
        p.style.top = at.y + "px";
        p.style.fontSize = at.fs + "px";
        if (at.ls) p.style.letterSpacing = at.ls + "px";
        if (at.rot) { // a tilted line (other OCR keeps them; bokuno writes none), turned around its centre
          p.style.transformOrigin = at.ox + "px " + at.oy + "px";
          p.style.transform = "rotate(" + at.rot + "deg)";
        }
      }
      el.appendChild(p);
    });
    el.addEventListener("click", (e) => { e.stopPropagation(); el.classList.toggle("open"); });
    return el;
  }

  function render() {
    state.page = Math.min(Math.max(0, state.page), Math.max(0, pages.length - 1));
    spread.replaceChildren();
    for (const i of group(state.page)) {
      const page = pages[i];
      const el = document.createElement("div");
      el.className = "page";
      el.style.width = page.w + "px";
      el.style.height = page.h + "px";
      el.style.backgroundImage = 'url("' + page.src + '")';
      // Smaller letters on top: later boxes lie on top, so where boxes overlap, dialogue lies over
      // the sound effect around it. A block's largest letters decide (lines.largest_letters, before
      // the cap: a balloon may mix sizes); equal letters, the larger box below.
      const area = (b) => (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]);
      const letters = (b) => b.big ?? (b.fs_raw || b.fs);
      const order = (a, c) => letters(c) - letters(a) || area(c) - area(a);
      for (const b of [...page.blocks].sort(order)) el.appendChild(blockEl(b, page));
      spread.appendChild(el);
    }
    document.body.classList.toggle("show-text", state.text);
    $("num").value = pages.length ? group(state.page).map((i) => i + 1).join("-") : "0";
    $("total").textContent = "/ " + pages.length;
    $("spreadBtn").setAttribute("aria-pressed", state.spread);
    $("coverBtn").setAttribute("aria-pressed", state.cover);
    $("coverBtn").style.display = state.spread ? "" : "none";
    $("textBtn").setAttribute("aria-pressed", state.text);
    fit();
    save();
  }

  function fit() {
    const g = group(state.page).map((i) => pages[i]);
    const w = g.reduce((s, p) => s + p.w, 0) || 1;
    const h = Math.max(1, ...g.map((p) => p.h));
    const top = bar.classList.contains("hidden") ? 0 : bar.offsetHeight; // keep the page clear of the bar
    const height = Math.max(1, stage.clientHeight - top);
    view = { scale: Math.min(stage.clientWidth / w, height / h), zoom: 1, x: 0, y: 0 };
    view.x = (stage.clientWidth - w * view.scale) / 2;
    view.y = top + (height - h * view.scale) / 2;
    apply();
  }

  function apply() {
    spread.style.transform = `translate(${view.x}px, ${view.y}px) scale(${view.scale * view.zoom})`;
  }

  function go(delta) {
    const g = group(state.page);
    const next = delta > 0 ? g[g.length - 1] + 1 : g[0] - 1;
    if (next < 0 || next >= pages.length) return;
    state.page = next;
    render();
  }

  function zoomAt(factor, cx, cy) {
    const old = view.scale * view.zoom;
    view.zoom = Math.min(8, Math.max(0.5, view.zoom * factor));
    const k = (view.scale * view.zoom) / old;
    view.x = cx - (cx - view.x) * k;
    view.y = cy - (cy - view.y) * k;
    apply();
  }

  // Panning and page turns. A press that doesn't move is a click: left third = next page
  // (manga reads right to left), right third = previous. Two fingers zoom (the page blocks the
  // browser's own pinch, which would zoom the bar too).
  let drag = null;
  const fingers = new Map();
  let pinch = null;
  const pair = () => {
    const [a, b] = [...fingers.values()];
    return { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2 };
  };
  stage.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch") fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (fingers.size === 2) {
      pinch = { ...pair(), zoom: view.zoom, x: view.x, y: view.y };
      drag = null;
      stage.classList.remove("dragging");
      return;
    }
    if (e.target.closest(".block")) return; // leave text selectable
    drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, moved: false };
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", (e) => {
    if (fingers.has(e.pointerId)) fingers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pinch && fingers.size >= 2) {
      const now = pair();
      view.zoom = Math.min(8, Math.max(0.5, pinch.zoom * now.d / pinch.d));
      const k = view.zoom / pinch.zoom; // the point under the fingers stays under them
      view.x = now.mx - (pinch.mx - pinch.x) * k;
      view.y = now.my - (pinch.my - pinch.y) * k;
      apply();
      return;
    }
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) { drag.moved = true; stage.classList.add("dragging"); }
    if (drag.moved) { view.x = drag.vx + dx; view.y = drag.vy + dy; apply(); }
  });
  const lift = (e) => {
    fingers.delete(e.pointerId);
    if (pinch && fingers.size < 2) { pinch = null; drag = null; return true; } // a pinch is no tap
    return false;
  };
  stage.addEventListener("pointercancel", (e) => { lift(e); drag = null; stage.classList.remove("dragging"); });
  stage.addEventListener("pointerup", (e) => {
    if (lift(e) || !drag) return;
    stage.classList.remove("dragging");
    // The outer thirds turn the page. The middle does nothing: a misplaced tap on a phone shouldn't
    // bring back the bar (it has its own button in the corner).
    if (!drag.moved) {
      document.querySelectorAll(".block.open").forEach((b) => b.classList.remove("open"));
      const third = stage.clientWidth / 3;
      if (e.clientX < third) go(1);
      else if (e.clientX > 2 * third) go(-1);
    }
    drag = null;
  });
  stage.addEventListener("wheel", (e) => {
    e.preventDefault();
    zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX, e.clientY);
  }, { passive: false });
  stage.addEventListener("dblclick", (e) => { if (!e.target.closest(".block")) fit(); });

  document.addEventListener("keydown", (e) => {
    if (e.target === $("num")) return;
    const k = e.key;
    if (k === "ArrowLeft" || k === "PageDown" || k === " ") { e.preventDefault(); go(1); }
    else if (k === "ArrowRight" || k === "PageUp") { e.preventDefault(); go(-1); }
    else if (k === "Home") { state.page = 0; render(); }
    else if (k === "End") { state.page = pages.length - 1; render(); }
    else if (k === "d" || k === "D") { state.spread = !state.spread; render(); }
    else if (k === "c" || k === "C") { state.cover = !state.cover; render(); }
    else if (k === "t" || k === "T") { state.text = !state.text; render(); }
    else if (k === "0") fit();
    else if (k === "h" || k === "H") toggleBar();
    else if ((k === "f" || k === "F") && document.fullscreenEnabled) toggleFullscreen();
  });

  function toggleBar() {
    state.barHidden = !state.barHidden;
    showBarState();
    save();
    fit();
  }
  function showBarState() {
    bar.classList.toggle("hidden", state.barHidden);
    document.body.classList.toggle("bar-hidden", state.barHidden);
  }

  function toggleFullscreen() {
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    else document.documentElement.requestFullscreen().catch(() => {});
  }
  document.addEventListener("fullscreenchange", () => {
    $("fullBtn").setAttribute("aria-pressed", !!document.fullscreenElement);
    fit();
  });

  $("fullBtn").hidden = !document.fullscreenEnabled;
  $("fullBtn").onclick = () => toggleFullscreen();
  $("hideBtn").onclick = () => toggleBar();
  $("showBar").onclick = () => toggleBar();
  showBarState();
  $("prev").onclick = () => go(-1);
  $("next").onclick = () => go(1);
  $("spreadBtn").onclick = () => { state.spread = !state.spread; render(); };
  $("coverBtn").onclick = () => { state.cover = !state.cover; render(); };
  $("textBtn").onclick = () => { state.text = !state.text; render(); };
  $("num").addEventListener("change", () => {
    const n = parseInt($("num").value, 10);
    if (!isNaN(n)) state.page = n - 1;
    render();
    $("num").blur();
  });
  window.addEventListener("resize", fit);
  render();
})();
</script>
</body>
</html>
"""
