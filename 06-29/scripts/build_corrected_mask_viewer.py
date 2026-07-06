"""Build a QC viewer showing ONLY the final chosen mask per sample (from
06-29/masks_v1_corrected/manifest.json) overlaid on its OCT image -- no candidate
comparison, just a review pass over the curated ground truth.

Example:
    python3 06-29/scripts/build_corrected_mask_viewer.py --out-html 06-29/qc/masks_v1_corrected_viewer.html
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

DISPLAY_WIDTH = 300

SOURCE_COLORS = {
    "refined": "#e34948",
    "cleaned": "#eda100",
    "prior": "#eb6834",
    "sam2pts": "#1baf7a",
    "filledpts": "#4a3aa7",
    "alignroi": "#2a78d6",
    "refined_filled": "#e87ba4",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a viewer over the final corrected mask set only.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--image-dir", type=Path, default=Path("06-25/dataset_review/img"))
    parser.add_argument("--mask-dir", type=Path, default=Path("06-29/masks_v1_corrected"))
    parser.add_argument("--out-html", type=Path, required=True)
    return parser.parse_args()


def array_to_jpeg_uri(arr: np.ndarray, quality: int = 84) -> str:
    buffer = io.BytesIO()
    Image.fromarray(arr).convert("RGB").save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def hex_to_rgb(hex_color: str) -> np.ndarray:
    hex_color = hex_color.lstrip("#")
    return np.array([int(hex_color[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def overlay_thumbnail(oct_img: Image.Image, mask_img: Image.Image, color_hex: str) -> tuple[str, tuple[int, int]]:
    width, height = oct_img.size
    disp_size = (DISPLAY_WIDTH, round(height * DISPLAY_WIDTH / width))
    oct_small = np.asarray(oct_img.resize(disp_size, Image.Resampling.LANCZOS))
    mask_small = np.asarray(mask_img.resize(disp_size, Image.Resampling.NEAREST)) > 0
    base = np.stack([oct_small] * 3, axis=-1).astype(np.float32)
    out = base.copy()
    color = hex_to_rgb(color_hex)
    alpha = 0.5
    out[mask_small] = (1 - alpha) * base[mask_small] + alpha * color
    return array_to_jpeg_uri(np.clip(out, 0, 255).astype(np.uint8)), disp_size


def main() -> None:
    args = parse_args()
    root = args.repo_root
    manifest = json.loads((root / args.mask_dir / "manifest.json").read_text())
    manifest.sort(key=lambda m: m["sample_id"])

    cards = []
    for entry in manifest:
        sample_id = entry["sample_id"]
        source = entry["source"]
        image_path = root / args.image_dir / f"{sample_id}__fulloct.jpg"
        mask_path = root / args.mask_dir / f"{sample_id}__corrected_mask.png"
        if not image_path.exists() or not mask_path.exists():
            continue

        oct_img = Image.open(image_path).convert("L")
        mask_img = Image.open(mask_path).convert("L")
        color = SOURCE_COLORS.get(source, "#898781")
        uri, _ = overlay_thumbnail(oct_img, mask_img, color)

        cards.append(f'''
        <div class="card" data-sample="{sample_id}" data-source="{source}">
          <img src="{uri}">
          <div class="cap">
            <span class="id">{sample_id}</span>
            <span class="badge" style="background:{color}">{source}</span>
          </div>
          <label class="flag-row"><input type="checkbox" class="flag-check"> flag for re-review</label>
          <input type="text" class="note" placeholder="note (optional)">
        </div>''')

    unresolved = 92 - len(cards)  # informational only if counts are off; harmless if exact
    legend_items = "".join(
        f'<span class="legend-item"><span class="swatch" style="background:{color}"></span>{key}</span>'
        for key, color in SOURCE_COLORS.items()
    )

    html = HTML_TEMPLATE.format(
        num_samples=len(cards),
        legend_items=legend_items,
        cards_html="".join(cards),
    )
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html)
    print(f"Wrote {args.out_html} ({len(cards)} samples)")


HTML_TEMPLATE = """<title>Corrected mask viewer</title>
<style>
  .cmv {{
    --surface-1: #fcfcfb; --surface-2: #f9f9f7; --text-primary: #0b0b0b;
    --text-secondary: #52514e; --muted: #898781; --hairline: #e1e0d9;
    --good: #0ca30c; --critical: #d03b3b; --accent: #2a78d6;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--surface-2); color: var(--text-primary);
    padding: 20px; max-width: 1400px; margin: 0 auto;
  }}
  @media (prefers-color-scheme: dark) {{
    .cmv {{ --surface-1: #1a1a19; --surface-2: #0d0d0d; --text-primary: #ffffff;
      --text-secondary: #c3c2b7; --muted: #898781; --hairline: #2c2c2a; --accent: #3987e5; }}
  }}
  .cmv h1 {{ font-size: 20px; margin-bottom: 4px; }}
  .cmv .subtitle {{ color: var(--text-secondary); font-size: 13px; margin-bottom: 12px; }}
  .cmv .legend {{ font-size: 12px; color: var(--text-secondary); margin-bottom: 14px; display: flex; flex-wrap: wrap; gap: 4px 14px; }}
  .cmv .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  .cmv .toolbar {{ position: sticky; top: 0; z-index: 5; background: var(--surface-2); padding: 10px 0; display: flex;
    gap: 10px; align-items: center; border-bottom: 1px solid var(--hairline); margin-bottom: 16px; flex-wrap: wrap; }}
  .cmv .toolbar input[type=text]:not(.note) {{ flex: 1; min-width: 160px; padding: 6px 10px; border: 1px solid var(--hairline);
    border-radius: 4px; background: var(--surface-1); color: var(--text-primary); }}
  .cmv .toolbar label {{ font-size: 13px; color: var(--text-secondary); white-space: nowrap; }}
  .cmv .toolbar select {{ padding: 6px 8px; border: 1px solid var(--hairline); border-radius: 4px; background: var(--surface-1); color: var(--text-primary); }}
  .cmv button {{ background: var(--accent); color: white; border: none; border-radius: 4px; padding: 7px 14px; cursor: pointer; font-size: 13px; }}
  .cmv button.ghost {{ background: transparent; color: var(--text-primary); border: 1px solid var(--hairline); }}
  .cmv .progress {{ font-size: 13px; color: var(--text-secondary); white-space: nowrap; }}
  .cmv .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px; }}
  .cmv .card {{ background: var(--surface-1); border: 1px solid var(--hairline); border-radius: 8px; padding: 8px; }}
  .cmv .card[data-hidden="1"] {{ display: none; }}
  .cmv .card.flagged {{ border-color: var(--critical); }}
  .cmv .card img {{ width: 100%; border-radius: 4px; display: block; }}
  .cmv .cap {{ display: flex; justify-content: space-between; align-items: center; margin-top: 6px; font-size: 12px; }}
  .cmv .cap .id {{ font-weight: 600; }}
  .cmv .badge {{ color: white; border-radius: 10px; padding: 1px 8px; font-size: 10px; }}
  .cmv .flag-row {{ display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--critical); margin-top: 6px; }}
  .cmv .note {{ width: 100%; margin-top: 4px; font-size: 11px; padding: 4px 6px; border: 1px solid var(--hairline);
    border-radius: 4px; background: var(--surface-2); color: var(--text-primary); box-sizing: border-box; }}
  .cmv .modal-backdrop {{ position: fixed; inset: 0; background: rgba(0,0,0,0.5); z-index: 20;
    display: flex; align-items: center; justify-content: center; }}
  .cmv .modal {{ background: var(--surface-1); border-radius: 8px; padding: 16px; width: min(680px, 90vw);
    max-height: 80vh; display: flex; flex-direction: column; gap: 10px; box-shadow: 0 8px 30px rgba(0,0,0,0.3); }}
  .cmv .modal-head {{ display: flex; justify-content: space-between; align-items: center; font-size: 13px; color: var(--text-secondary); }}
  .cmv #exportText {{ flex: 1; min-height: 300px; font-family: ui-monospace, monospace; font-size: 12px;
    background: var(--surface-2); color: var(--text-primary); border: 1px solid var(--hairline); border-radius: 4px; padding: 10px; }}
  .cmv .modal-actions {{ display: flex; align-items: center; gap: 10px; }}
  .cmv #copyStatus {{ font-size: 12px; color: var(--good); }}
</style>
<div class="cmv">
  <h1>Corrected mask viewer</h1>
  <div class="subtitle">{num_samples} samples &middot; final picked mask only, color-coded by source</div>
  <div class="legend">{legend_items}</div>
  <div class="toolbar">
    <input type="text" id="filterInput" placeholder="filter by sample id...">
    <label>source: <select id="sourceFilter"><option value="">all</option></select></label>
    <label><input type="checkbox" id="flaggedOnly"> flagged only</label>
    <span class="progress" id="progressLabel">0 flagged</span>
    <button id="exportBtn">Export flags (JSON)</button>
  </div>
  <div class="grid">{cards_html}</div>
  <div id="exportModal" class="modal-backdrop" style="display:none">
    <div class="modal">
      <div class="modal-head">
        <span>Flagged samples (auto-saved in this browser)</span>
        <button id="modalCloseBtn" class="ghost">Close</button>
      </div>
      <textarea id="exportText" readonly></textarea>
      <div class="modal-actions">
        <button id="copyBtn">Copy to clipboard</button>
        <span id="copyStatus"></span>
      </div>
    </div>
  </div>
</div>
<script>
(function () {{
  var STORAGE_KEY = 'correctedMaskViewerFlags';
  var flags = {{}};
  try {{ flags = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{{}}'); }} catch (e) {{ flags = {{}}; }}

  var cards = document.querySelectorAll('.cmv .card');
  var sourceFilter = document.getElementById('sourceFilter');
  var seenSources = {{}};
  cards.forEach(function (card) {{ seenSources[card.getAttribute('data-source')] = true; }});
  Object.keys(seenSources).sort().forEach(function (s) {{
    var opt = document.createElement('option');
    opt.value = s; opt.textContent = s;
    sourceFilter.appendChild(opt);
  }});

  function updateProgress() {{
    document.getElementById('progressLabel').textContent = Object.keys(flags).length + ' flagged';
  }}

  function persist() {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(flags)); }}

  cards.forEach(function (card) {{
    var sampleId = card.getAttribute('data-sample');
    var checkbox = card.querySelector('.flag-check');
    var note = card.querySelector('.note');
    if (flags[sampleId]) {{
      checkbox.checked = true;
      card.classList.add('flagged');
      note.value = flags[sampleId].note || '';
    }}
    checkbox.addEventListener('change', function () {{
      if (checkbox.checked) {{
        flags[sampleId] = {{ note: note.value }};
      }} else {{
        delete flags[sampleId];
      }}
      card.classList.toggle('flagged', checkbox.checked);
      persist();
      updateProgress();
    }});
    note.addEventListener('input', function () {{
      if (flags[sampleId]) {{ flags[sampleId].note = note.value; persist(); }}
    }});
  }});

  function applyFilters() {{
    var q = document.getElementById('filterInput').value.trim().toLowerCase();
    var source = sourceFilter.value;
    var flaggedOnly = document.getElementById('flaggedOnly').checked;
    cards.forEach(function (card) {{
      var sampleId = card.getAttribute('data-sample');
      var cardSource = card.getAttribute('data-source');
      var visible = (!q || sampleId.indexOf(q) !== -1) && (!source || cardSource === source) && (!flaggedOnly || flags[sampleId]);
      card.setAttribute('data-hidden', visible ? '0' : '1');
    }});
  }}
  document.getElementById('filterInput').addEventListener('input', applyFilters);
  sourceFilter.addEventListener('change', applyFilters);
  document.getElementById('flaggedOnly').addEventListener('change', applyFilters);

  var modal = document.getElementById('exportModal');
  var exportText = document.getElementById('exportText');
  var copyStatus = document.getElementById('copyStatus');
  document.getElementById('exportBtn').addEventListener('click', function () {{
    exportText.value = JSON.stringify(flags, null, 2);
    copyStatus.textContent = '';
    modal.style.display = 'flex';
    exportText.focus();
    exportText.select();
  }});
  document.getElementById('modalCloseBtn').addEventListener('click', function () {{ modal.style.display = 'none'; }});
  modal.addEventListener('click', function (e) {{ if (e.target === modal) modal.style.display = 'none'; }});
  document.getElementById('copyBtn').addEventListener('click', function () {{
    exportText.select();
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(exportText.value).then(function () {{
        copyStatus.textContent = 'Copied.';
      }}).catch(function () {{
        copyStatus.textContent = document.execCommand('copy') ? 'Copied.' : 'Copy failed — select the text and press Cmd/Ctrl+C.';
      }});
    }} else {{
      copyStatus.textContent = document.execCommand('copy') ? 'Copied.' : 'Copy failed — select the text and press Cmd/Ctrl+C.';
    }}
  }});

  updateProgress();
}})();
</script>
"""


if __name__ == "__main__":
    main()
