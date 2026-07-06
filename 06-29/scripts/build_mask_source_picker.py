"""Build a single-page picker to visually compare every known mask candidate for every
sample, so a human can decide which mask source is actually correct per sample.

Known mask sources checked (not all samples have all of them):
  - 06-29/masks_v1_sam2_refined/*__refined_mask.png      (current training/eval ground truth)
  - 06-29/priors_from_06-25/cleaned_masks/*__clean_mask.png
  - 06-29/priors_from_06-25/masks/*__prior_mask.png        (raw black-bg threshold prior)
  - 06-29/priors_from_06-25/prior_pts/masks/*__sam2_mask.png
  - 06-29/priors_from_06-25/prior_pts/filled_masks/*__filled_mask.png
  - alignment_review/img/*__oct_mask.png                   (coarse ROI, likely NOT tissue-precise)

Also computes one more candidate on the fly: the current refined mask with interior holes
filled, using the same "cracks/voids = tissue" policy already established in fill_samples.py
(binary_fill_holes -> binary_closing -> binary_fill_holes -> drop tiny specks), but applied to
all 92 samples instead of just the 10 fill_samples.py originally covered. 90/92 refined masks
turned out to have at least one interior hole (some enormous -- e.g. kier_1_5f is 26% hole), so
this is offered everywhere, not just for the originally-flagged samples.

The actual H&E section image/mask (alignment_review/img/*__he.jpg, *__he_mask.png) is shown
as a non-clickable reference, since it's real ground-truth tissue but in a different image space.

Selections are recorded client-side (clicking a card) and can be exported as JSON.

Example:
    python3 06-29/scripts/build_mask_source_picker.py --out-html 06-29/qc/mask_source_picker.html
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

DISPLAY_WIDTH = 220

# Same policy/algorithm as fill_samples.py: "cracks/voids = tissue".
FILL_CLOSE_FRAC = 0.010
FILL_MIN_FRAC = 0.001


def fill_holes(mask: np.ndarray) -> np.ndarray:
    filled = ndimage.binary_fill_holes(mask)
    radius = max(1, int(min(filled.shape) * FILL_CLOSE_FRAC))
    filled = ndimage.binary_closing(filled, np.ones((3, 3)), iterations=radius)
    filled = ndimage.binary_fill_holes(filled)
    labeled, num = ndimage.label(filled)
    if num == 0:
        return filled
    sizes = ndimage.sum(np.ones_like(filled), labeled, np.arange(1, num + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= FILL_MIN_FRAC * filled.size]
    return np.isin(labeled, keep) if keep else filled


SOURCES = [
    # (key, glob suffix, dir, color hex, short description)
    ("refined", "__refined_mask.png", "06-29/masks_v1_sam2_refined", "#e34948", "current ground truth (SAM2-refined)"),
    ("cleaned", "__clean_mask.png", "06-29/priors_from_06-25/cleaned_masks", "#eda100", "cleaned black-bg prior"),
    ("prior", "__prior_mask.png", "06-29/priors_from_06-25/masks", "#eb6834", "raw black-bg threshold prior"),
    ("sam2pts", "__sam2_mask.png", "06-29/priors_from_06-25/prior_pts/masks", "#1baf7a", "SAM2 points-only pass"),
    ("filledpts", "__filled_mask.png", "06-29/priors_from_06-25/prior_pts/filled_masks", "#4a3aa7", "SAM2 points, filled"),
    ("alignroi", "__oct_mask.png", "alignment_review/img", "#2a78d6", "alignment ROI (coarse, likely not tissue-precise)"),
]

FLAGGED_DEFAULT = {"kite_2_bc", "lima_1_a1", "goph_fb", "gobi_1_f9", "fifa_1_02", "sumo_1_11", "tuah_2_7f"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a visual mask-source picker across all known mask candidates.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--image-dir", type=Path, default=Path("06-25/dataset_review/img"))
    parser.add_argument("--out-html", type=Path, required=True)
    return parser.parse_args()


def array_to_jpeg_uri(arr: np.ndarray, quality: int = 82) -> str:
    buffer = io.BytesIO()
    Image.fromarray(arr).convert("RGB").save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def hex_to_rgb(hex_color: str) -> np.ndarray:
    hex_color = hex_color.lstrip("#")
    return np.array([int(hex_color[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def resize_mask_bool(mask_arr: np.ndarray, disp_size: tuple[int, int]) -> np.ndarray:
    mask_img = Image.fromarray(mask_arr.astype(np.uint8) * 255).resize(disp_size, Image.Resampling.NEAREST)
    return np.asarray(mask_img) > 0


def tint_thumbnail(oct_small: np.ndarray, mask_small: np.ndarray, color_hex: str) -> str:
    base = np.stack([oct_small] * 3, axis=-1).astype(np.float32)
    out = base.copy()
    color = hex_to_rgb(color_hex)
    alpha = 0.5
    out[mask_small] = (1 - alpha) * base[mask_small] + alpha * color
    return array_to_jpeg_uri(np.clip(out, 0, 255).astype(np.uint8))


def main() -> None:
    args = parse_args()
    root = args.repo_root

    image_paths = sorted((root / args.image_dir).glob("*__fulloct.jpg"))
    sample_ids = [p.name[: -len("__fulloct.jpg")] for p in image_paths]

    rows_html = []
    for sample_id in sample_ids:
        image_path = root / args.image_dir / f"{sample_id}__fulloct.jpg"
        image = Image.open(image_path).convert("L")
        width, height = image.size
        disp_size = (DISPLAY_WIDTH, round(height * DISPLAY_WIDTH / width))
        oct_small = np.asarray(image.resize(disp_size, Image.Resampling.LANCZOS))
        oct_uri = array_to_jpeg_uri(oct_small)

        cards = []
        for key, suffix, source_dir, color, desc in SOURCES:
            mask_path = root / source_dir / f"{sample_id}{suffix}"
            if not mask_path.exists():
                continue
            mask_full = np.asarray(Image.open(mask_path).convert("L")) > 0
            mask_small = resize_mask_bool(mask_full, disp_size)
            uri = tint_thumbnail(oct_small, mask_small, color)
            cards.append(f'''
              <div class="card" data-source="{key}" style="--tint:{color}">
                <img src="{uri}">
                <div class="card-label">{key}</div>
                <div class="card-desc">{desc}</div>
              </div>''')

            if key == "refined":
                filled_full = fill_holes(mask_full)
                hole_frac = (filled_full & ~mask_full).sum() / max(mask_full.sum(), 1)
                filled_small = resize_mask_bool(filled_full, disp_size)
                filled_uri = tint_thumbnail(oct_small, filled_small, "#e87ba4")
                cards.append(f'''
                  <div class="card" data-source="refined_filled" style="--tint:#e87ba4">
                    <img src="{filled_uri}">
                    <div class="card-label">refined_filled</div>
                    <div class="card-desc">refined, interior holes filled ({hole_frac:.1%} of tissue added)</div>
                  </div>''')

        he_path = root / "alignment_review/img" / f"{sample_id}__he.jpg"
        he_html = ""
        if he_path.exists():
            he_img = Image.open(he_path).convert("RGB")
            he_disp = (DISPLAY_WIDTH, round(he_img.size[1] * DISPLAY_WIDTH / he_img.size[0]))
            he_uri = array_to_jpeg_uri(np.asarray(he_img.resize(he_disp, Image.Resampling.LANCZOS)))
            he_html = f'''
              <div class="card reference">
                <img src="{he_uri}">
                <div class="card-label">H&amp;E (reference)</div>
                <div class="card-desc">actual histology, different image space</div>
              </div>'''

        flagged = sample_id in FLAGGED_DEFAULT
        rows_html.append(f'''
        <div class="row" data-sample="{sample_id}">
          <div class="row-head">
            <span class="sample-id">{sample_id}</span>
            {'<span class="flag">flagged low-dice</span>' if flagged else ''}
            <span class="picked-label"></span>
            <input class="note" type="text" placeholder="note (optional)">
          </div>
          <div class="cards">
            <div class="card oct-card"><img src="{oct_uri}"><div class="card-label">OCT (no overlay)</div></div>
            {''.join(cards)}
            <div class="card unsure" data-source="unsure">
              <div class="unsure-box">?</div>
              <div class="card-label">none look right</div>
            </div>
            {he_html}
          </div>
        </div>''')

    legend_entries = [(key, color, desc) for key, _, _, color, desc in SOURCES]
    legend_entries.insert(1, ("refined_filled", "#e87ba4", "refined, interior holes filled (computed on the fly)"))
    legend_items = "".join(
        f'<span class="legend-item"><span class="swatch" style="background:{color}"></span>{key} &mdash; {desc}</span>'
        for key, color, desc in legend_entries
    )

    html = HTML_TEMPLATE.format(
        num_samples=len(sample_ids),
        legend_items=legend_items,
        rows_html="".join(rows_html),
    )
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html)
    print(f"Wrote {args.out_html} ({len(sample_ids)} samples)")


HTML_TEMPLATE = """<title>Mask source picker</title>
<style>
  .msp {{
    --surface-1: #fcfcfb; --surface-2: #f9f9f7; --text-primary: #0b0b0b;
    --text-secondary: #52514e; --muted: #898781; --hairline: #e1e0d9;
    --good: #0ca30c; --critical: #d03b3b; --accent: #2a78d6;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--surface-2); color: var(--text-primary);
    padding: 20px; max-width: 1400px; margin: 0 auto;
  }}
  @media (prefers-color-scheme: dark) {{
    .msp {{ --surface-1: #1a1a19; --surface-2: #0d0d0d; --text-primary: #ffffff;
      --text-secondary: #c3c2b7; --muted: #898781; --hairline: #2c2c2a; --accent: #3987e5; }}
  }}
  .msp h1 {{ font-size: 20px; margin-bottom: 4px; }}
  .msp .subtitle {{ color: var(--text-secondary); font-size: 13px; margin-bottom: 12px; }}
  .msp .legend {{ font-size: 12px; color: var(--text-secondary); margin-bottom: 14px; display: flex; flex-wrap: wrap; gap: 4px 16px; }}
  .msp .swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
  .msp .toolbar {{ position: sticky; top: 0; z-index: 5; background: var(--surface-2); padding: 10px 0; display: flex;
    gap: 10px; align-items: center; border-bottom: 1px solid var(--hairline); margin-bottom: 16px; }}
  .msp .toolbar input[type=text] {{ flex: 1; padding: 6px 10px; border: 1px solid var(--hairline); border-radius: 4px;
    background: var(--surface-1); color: var(--text-primary); }}
  .msp .toolbar label {{ font-size: 13px; color: var(--text-secondary); white-space: nowrap; }}
  .msp button {{ background: var(--accent); color: white; border: none; border-radius: 4px; padding: 7px 14px;
    cursor: pointer; font-size: 13px; white-space: nowrap; }}
  .msp .progress {{ font-size: 13px; color: var(--text-secondary); white-space: nowrap; }}
  .msp .row {{ background: var(--surface-1); border: 1px solid var(--hairline); border-radius: 8px;
    padding: 12px; margin-bottom: 14px; }}
  .msp .row.done {{ border-color: var(--good); }}
  .msp .row-head {{ display: flex; align-items: center; gap: 10px; margin-bottom: 8px; flex-wrap: wrap; }}
  .msp .sample-id {{ font-weight: 600; font-size: 14px; }}
  .msp .flag {{ font-size: 11px; color: var(--critical); border: 1px solid var(--critical); border-radius: 10px; padding: 1px 8px; }}
  .msp .picked-label {{ font-size: 12px; color: var(--good); font-weight: 600; }}
  .msp .note {{ margin-left: auto; font-size: 12px; padding: 4px 8px; border: 1px solid var(--hairline);
    border-radius: 4px; background: var(--surface-2); color: var(--text-primary); width: 200px; }}
  .msp .cards {{ display: flex; gap: 8px; overflow-x: auto; padding-bottom: 4px; }}
  .msp .card {{ flex: 0 0 auto; width: {display_width}px; cursor: pointer; border: 2px solid transparent;
    border-radius: 6px; padding: 4px; text-align: center; }}
  .msp .card:not(.reference):not(.oct-card):hover {{ border-color: var(--muted); }}
  .msp .card.selected {{ border-color: var(--good); background: rgba(12,163,12,0.08); }}
  .msp .card img {{ width: 100%; border-radius: 4px; display: block; }}
  .msp .card-label {{ font-size: 11px; font-weight: 600; margin-top: 4px; }}
  .msp .card-desc {{ font-size: 10px; color: var(--muted); }}
  .msp .card.oct-card, .msp .card.reference {{ cursor: default; opacity: 0.85; }}
  .msp .card.unsure {{ display: flex; flex-direction: column; justify-content: center; }}
  .msp .unsure-box {{ font-size: 28px; color: var(--muted); border: 2px dashed var(--hairline); border-radius: 6px;
    height: {display_height}px; display: flex; align-items: center; justify-content: center; }}
  .msp .row[data-hidden="1"] {{ display: none; }}
  .msp .modal-backdrop {{ position: fixed; inset: 0; background: rgba(0,0,0,0.5); z-index: 20;
    display: flex; align-items: center; justify-content: center; }}
  .msp .modal {{ background: var(--surface-1); border-radius: 8px; padding: 16px; width: min(680px, 90vw);
    max-height: 80vh; display: flex; flex-direction: column; gap: 10px; box-shadow: 0 8px 30px rgba(0,0,0,0.3); }}
  .msp .modal-head {{ display: flex; justify-content: space-between; align-items: center; font-size: 13px; color: var(--text-secondary); }}
  .msp #exportText {{ flex: 1; min-height: 300px; font-family: ui-monospace, monospace; font-size: 12px;
    background: var(--surface-2); color: var(--text-primary); border: 1px solid var(--hairline); border-radius: 4px; padding: 10px; }}
  .msp .modal-actions {{ display: flex; align-items: center; gap: 10px; }}
  .msp button.ghost {{ background: transparent; color: var(--text-primary); border: 1px solid var(--hairline); }}
  .msp #copyStatus {{ font-size: 12px; color: var(--good); }}
</style>
<div class="msp">
  <h1>Mask source picker</h1>
  <div class="subtitle">{num_samples} samples &middot; click the card you believe is the correct tissue mask for each sample</div>
  <div class="legend">{legend_items}</div>
  <div class="toolbar">
    <input type="text" id="filterInput" placeholder="filter by sample id...">
    <label><input type="checkbox" id="flaggedOnly"> flagged only</label>
    <label><input type="checkbox" id="unlabeledOnly"> unlabeled only</label>
    <span class="progress" id="progressLabel">0 / {num_samples} picked</span>
    <button id="exportBtn">Export selections (JSON)</button>
  </div>
  {rows_html}
  <div id="exportModal" class="modal-backdrop" style="display:none">
    <div class="modal">
      <div class="modal-head">
        <span>Your selections (also auto-saved in this browser)</span>
        <button id="modalCloseBtn" class="ghost">Close</button>
      </div>
      <textarea id="exportText" readonly></textarea>
      <div class="modal-actions">
        <button id="copyBtn">Copy to clipboard</button>
        <button id="downloadBtn" class="ghost">Try download instead</button>
        <span id="copyStatus"></span>
      </div>
    </div>
  </div>
</div>
<script>
(function () {{
  var STORAGE_KEY = 'octMaskPickerSelections';
  var selections = {{}};
  try {{ selections = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{{}}'); }} catch (e) {{ selections = {{}}; }}

  var rows = document.querySelectorAll('.msp .row');
  var totalRows = rows.length;

  function updateProgress() {{
    var picked = Object.keys(selections).length;
    document.getElementById('progressLabel').textContent = picked + ' / ' + totalRows + ' picked';
  }}

  function applySelectionToRow(row) {{
    var sampleId = row.getAttribute('data-sample');
    var picked = selections[sampleId];
    row.querySelectorAll('.card[data-source]').forEach(function (card) {{
      card.classList.toggle('selected', picked && picked.source === card.getAttribute('data-source'));
    }});
    var label = row.querySelector('.picked-label');
    label.textContent = picked ? ('picked: ' + picked.source) : '';
    row.classList.toggle('done', !!picked);
    if (picked && picked.note) row.querySelector('.note').value = picked.note;
  }}

  rows.forEach(function (row) {{
    applySelectionToRow(row);
    var sampleId = row.getAttribute('data-sample');
    row.querySelectorAll('.card[data-source]').forEach(function (card) {{
      card.addEventListener('click', function () {{
        var source = card.getAttribute('data-source');
        var existingNote = (selections[sampleId] && selections[sampleId].note) || '';
        selections[sampleId] = {{ source: source, note: existingNote }};
        localStorage.setItem(STORAGE_KEY, JSON.stringify(selections));
        applySelectionToRow(row);
        updateProgress();
      }});
    }});
    row.querySelector('.note').addEventListener('input', function (e) {{
      if (!selections[sampleId]) return;
      selections[sampleId].note = e.target.value;
      localStorage.setItem(STORAGE_KEY, JSON.stringify(selections));
    }});
  }});

  var modal = document.getElementById('exportModal');
  var exportText = document.getElementById('exportText');
  var copyStatus = document.getElementById('copyStatus');

  document.getElementById('exportBtn').addEventListener('click', function () {{
    exportText.value = JSON.stringify(selections, null, 2);
    copyStatus.textContent = '';
    modal.style.display = 'flex';
    exportText.focus();
    exportText.select();
  }});
  document.getElementById('modalCloseBtn').addEventListener('click', function () {{
    modal.style.display = 'none';
  }});
  modal.addEventListener('click', function (e) {{
    if (e.target === modal) modal.style.display = 'none';
  }});
  document.getElementById('copyBtn').addEventListener('click', function () {{
    exportText.select();
    var copied = false;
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
  document.getElementById('downloadBtn').addEventListener('click', function () {{
    try {{
      var blob = new Blob([exportText.value], {{ type: 'application/json' }});
      var url = URL.createObjectURL(blob);
      var a = document.createElement('a');
      a.href = url;
      a.download = 'mask_source_selections.json';
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(function () {{ URL.revokeObjectURL(url); }}, 1000);
    }} catch (e) {{
      copyStatus.textContent = 'Download blocked here — use Copy to clipboard instead.';
    }}
  }});

  function applyFilters() {{
    var q = document.getElementById('filterInput').value.trim().toLowerCase();
    var flaggedOnly = document.getElementById('flaggedOnly').checked;
    var unlabeledOnly = document.getElementById('unlabeledOnly').checked;
    rows.forEach(function (row) {{
      var sampleId = row.getAttribute('data-sample');
      var isFlagged = !!row.querySelector('.flag');
      var isLabeled = !!selections[sampleId];
      var visible = (!q || sampleId.indexOf(q) !== -1) && (!flaggedOnly || isFlagged) && (!unlabeledOnly || !isLabeled);
      row.setAttribute('data-hidden', visible ? '0' : '1');
    }});
  }}
  document.getElementById('filterInput').addEventListener('input', applyFilters);
  document.getElementById('flaggedOnly').addEventListener('change', applyFilters);
  document.getElementById('unlabeledOnly').addEventListener('change', applyFilters);

  updateProgress();
}})();
</script>
""".replace("{display_width}", str(DISPLAY_WIDTH)).replace("{display_height}", str(round(DISPLAY_WIDTH * 0.8)))


if __name__ == "__main__":
    main()
