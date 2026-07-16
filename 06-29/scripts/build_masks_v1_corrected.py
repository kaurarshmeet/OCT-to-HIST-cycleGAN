"""Build the curated ground-truth mask set from a mask_source_picker.html selections
export (06-29/qc/mask_source_selections.json). Every mask is resized (nearest-neighbor)
to match its sample's 06-25/dataset_review/img/<id>__fulloct.jpg resolution, so the output
directory is a drop-in replacement for 06-29/masks_v1_sam2_refined.

Example:
    python3 06-29/scripts/build_masks_v1_corrected.py \
        --selections 06-29/qc/mask_source_selections.json \
        --out-dir 06-29/masks_v1_corrected
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = REPO_ROOT / "06-25/dataset_review/img"

# Must match the source list in build_mask_source_picker.py.
SOURCE_PATHS = {
    "refined": (REPO_ROOT / "06-29/masks_v1_sam2_refined", "__refined_mask.png"),
    "cleaned": (REPO_ROOT / "06-29/priors_from_06-25/cleaned_masks", "__clean_mask.png"),
    "prior": (REPO_ROOT / "06-29/priors_from_06-25/masks", "__prior_mask.png"),
    "sam2pts": (REPO_ROOT / "06-29/priors_from_06-25/prior_pts/masks", "__sam2_mask.png"),
    "filledpts": (REPO_ROOT / "06-29/priors_from_06-25/prior_pts/filled_masks", "__filled_mask.png"),
    "alignroi": (REPO_ROOT / "alignment_review/img", "__oct_mask.png"),
}

# Same "cracks/voids = tissue" policy as fill_samples.py.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assemble the curated mask set from picker selections.")
    parser.add_argument("--selections", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "06-29/masks_v1_corrected")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selections = json.loads(args.selections.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    skipped = []
    for sample_id, choice in sorted(selections.items()):
        source = choice.get("source")
        image_path = IMAGE_DIR / f"{sample_id}__fulloct.jpg"
        if not image_path.exists():
            skipped.append((sample_id, source, "missing OCT image"))
            continue
        target_size = Image.open(image_path).size

        if not source or source == "unsure":
            skipped.append((sample_id, source, "marked unsure / no pick"))
            continue

        if source == "refined_filled":
            refined_dir, refined_suffix = SOURCE_PATHS["refined"]
            refined_path = refined_dir / f"{sample_id}{refined_suffix}"
            if not refined_path.exists():
                skipped.append((sample_id, source, f"missing base file {refined_path}"))
                continue
            base_mask = np.asarray(Image.open(refined_path).convert("L")) > 0
            mask_arr = fill_holes(base_mask)
            provenance = f"{refined_path} (+ holes filled, same policy as fill_samples.py)"
        elif source in SOURCE_PATHS:
            source_dir, suffix = SOURCE_PATHS[source]
            mask_path = source_dir / f"{sample_id}{suffix}"
            if not mask_path.exists():
                skipped.append((sample_id, source, f"missing file {mask_path}"))
                continue
            mask_arr = np.asarray(Image.open(mask_path).convert("L")) > 0
            provenance = str(mask_path)
        else:
            skipped.append((sample_id, source, "unknown source key"))
            continue

        out_img = Image.fromarray(mask_arr.astype(np.uint8) * 255)
        if out_img.size != target_size:
            out_img = out_img.resize(target_size, Image.Resampling.NEAREST)
        out_path = args.out_dir / f"{sample_id}__corrected_mask.png"
        out_img.save(out_path)
        manifest.append(
            {
                "sample_id": sample_id,
                "source": source,
                "provenance": provenance,
                "note": choice.get("note", ""),
                "positive_fraction": float(mask_arr.mean()),
            }
        )

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {len(manifest)} masks to {args.out_dir}")
    if skipped:
        print(f"\n{len(skipped)} skipped (no mask produced):")
        for sid, source, reason in skipped:
            print(f"  {sid} ({source}): {reason}")

    from collections import Counter

    counts = Counter(m["source"] for m in manifest)
    print("\nSource breakdown:")
    for source, count in counts.most_common():
        print(f"  {source:16s} {count}")


if __name__ == "__main__":
    main()
