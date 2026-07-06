"""Merge edited masks from mask_editor.html (downloaded individually, or unzipped
from its "Download all edited (ZIP)" export) back into 06-29/masks_v1_corrected/,
upscaling from the editor's working resolution to each sample's native OCT resolution.

Example:
    python3 06-29/scripts/apply_edited_masks.py --edited-dir ~/Downloads/edited_masks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = REPO_ROOT / "06-25/dataset_review/img"
DEFAULT_MASK_DIR = REPO_ROOT / "06-29/masks_v1_corrected"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge hand-edited masks back into masks_v1_corrected/.")
    parser.add_argument("--edited-dir", type=Path, required=True, help="Folder of <sample_id>__corrected_mask.png files.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MASK_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.out_dir / "manifest.json"
    manifest_by_id = {m["sample_id"]: m for m in json.loads(manifest_path.read_text())} if manifest_path.exists() else {}

    edited_files = sorted(args.edited_dir.glob("*__corrected_mask.png"))
    if not edited_files:
        raise SystemExit(f"No *__corrected_mask.png files found in {args.edited_dir}")

    updated = []
    for path in edited_files:
        sample_id = path.name[: -len("__corrected_mask.png")]
        image_path = IMAGE_DIR / f"{sample_id}__fulloct.jpg"
        if not image_path.exists():
            print(f"{sample_id}: SKIP (no matching OCT image at {image_path})")
            continue

        target_size = Image.open(image_path).size
        mask = Image.open(path).convert("L")
        if mask.size != target_size:
            mask = mask.resize(target_size, Image.Resampling.NEAREST)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_path = args.out_dir / f"{sample_id}__corrected_mask.png"
        mask.save(out_path)

        previous_source = manifest_by_id.get(sample_id, {}).get("source", "unknown")
        manifest_by_id[sample_id] = {
            "sample_id": sample_id,
            "source": "manual_edit",
            "provenance": f"hand-edited in mask_editor.html (was: {previous_source})",
            "note": "",
            "positive_fraction": float((np.asarray(mask) > 127).mean()),
        }
        updated.append(sample_id)
        print(f"{sample_id}: merged ({target_size[0]}x{target_size[1]}, was '{previous_source}')")

    manifest = sorted(manifest_by_id.values(), key=lambda m: m["sample_id"])
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nMerged {len(updated)} edited mask(s) into {args.out_dir}")


if __name__ == "__main__":
    main()
