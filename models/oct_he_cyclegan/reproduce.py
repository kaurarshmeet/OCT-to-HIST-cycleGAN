#!/usr/bin/env python3
"""
Faithful reproduction of OCT_HE_CycleGAN_Colab.ipynb (Catalyst OCT->H&E CycleGAN).

This driver replaces the notebook's Colab cells (Drive mount / display) with
env-var config, then runs the SAME prep (Cell 2) and the SAME embedded model
(cyclegan_tiles.py, Cell 4) the notebook runs. All prep functions below are
lifted VERBATIM from the notebook; only the orchestration around them is new.

Config via environment variables (with notebook defaults):
  RAW_DIR        dir holding *_oct.tiff/*_section.tiff (+ _training_list.txt,
                 _testing_list.txt, roi_table.csv)            [required]
  OUTPUT_DIR     work dir for checkpoints/previews/predictions [required]
  PROCESSED_DIR  where resized local copies are written        [default OUTPUT_DIR/processed_input]
  INPUT_RES      um/pixel of RAW_DIR images          [2.0]
  TARGET_RES     um/pixel to resize to               [5.0]
  PATCH_SIZE     [256]   BATCH_SIZE [1]   STEPS [100000]   LR [2e-4]
  SAMPLES_PER_EPOCH [2000]   PREVIEW_EVERY [500]
  MAX_BACKGROUND_FRACTION [0.5]
  MASKED_INSTANCE_NORM [1]   WEAKLY_PAIRED_SAMPLING [1]
  RUN_FINAL_PREDICTION [1]   RUN_TEST [0]   DEVICE [cuda]
"""
import os, sys, re, csv, time, shutil, importlib.util
from datetime import datetime
from pathlib import Path
import numpy as np
import tifffile
from PIL import Image

# ---------------------------------------------------------------- config (Cell 1)
def _envf(k, d): return float(os.environ.get(k, d))
def _envi(k, d): return int(os.environ.get(k, d))
def _envb(k, d): return str(os.environ.get(k, d)).lower() in ("1","true","yes","on")

INPUT_FOLDER  = os.environ["RAW_DIR"]
OUTPUT_FOLDER = os.environ["OUTPUT_DIR"]
INPUT_RESOLUTION_UM_PER_PIXEL  = _envf("INPUT_RES", "2.0")
TARGET_RESOLUTION_UM_PER_PIXEL = _envf("TARGET_RES", "5.0")
PATCH_SIZE = _envi("PATCH_SIZE", "256")
BATCH_SIZE = _envi("BATCH_SIZE", "1")
STEPS = _envi("STEPS", "100000")
LEARNING_RATE = _envf("LR", "2e-4")
DECAY_AFTER = _envi("DECAY_AFTER", str(STEPS // 2))
SAMPLES_PER_EPOCH = _envi("SAMPLES_PER_EPOCH", "2000")
PREVIEW_EVERY = _envi("PREVIEW_EVERY", "500")
ROI_TABLE_NAME = "roi_table.csv"
ROI_MIN_RADIUS_PATCH_HALF_FRACTION = _envf("ROI_MIN_RADIUS_PATCH_HALF_FRACTION", "0.25")
MAX_BACKGROUND_FRACTION = _envf("MAX_BACKGROUND_FRACTION", "0.5")
A_BACKGROUND_MODE = os.environ.get("A_BACKGROUND_MODE", "auto")
B_BACKGROUND_MODE = os.environ.get("B_BACKGROUND_MODE", "auto")
CACHE_GB = _envf("CACHE_GB", "0")
MASKED_INSTANCE_NORM = _envb("MASKED_INSTANCE_NORM", "1")
WEAKLY_PAIRED_SAMPLING = _envb("WEAKLY_PAIRED_SAMPLING", "1")
RUN_FINAL_PREDICTION = _envb("RUN_FINAL_PREDICTION", "1")
RUN_TEST = _envb("RUN_TEST", "0")
DEVICE = os.environ.get("DEVICE", "cuda")

INPUT_ROOT = Path(INPUT_FOLDER)
OUTPUT_DIR = Path(OUTPUT_FOLDER)
PRED_DIR = OUTPUT_DIR / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)

# DATA_DIR resolution like the notebook (tiffs may sit under input_images/)
DATA_DIR = INPUT_ROOT
if not list(DATA_DIR.glob("*_oct.tif*")) and (INPUT_ROOT / "input_images").exists():
    DATA_DIR = INPUT_ROOT / "input_images"
SOURCE_DATA_DIR = DATA_DIR

PROCESSED_DIR = Path(os.environ.get("PROCESSED_DIR", str(OUTPUT_DIR / "processed_input")))

TRAINING_LIST_NAME = "_training_list.txt"
TESTING_LIST_NAME = "_testing_list.txt"

# resize derived (Cell 1)
if INPUT_RESOLUTION_UM_PER_PIXEL <= 0 or TARGET_RESOLUTION_UM_PER_PIXEL <= 0:
    raise ValueError("resolutions must be positive")
RESIZE_SCALE = INPUT_RESOLUTION_UM_PER_PIXEL / TARGET_RESOLUTION_UM_PER_PIXEL
RESIZE_IMAGES = abs(RESIZE_SCALE - 1.0) > 1e-6
RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS
RESAMPLE_NEAREST = getattr(Image, "Resampling", Image).NEAREST

LOG_PATH = OUTPUT_DIR / f"run_log_{datetime.now():%Y%m%d_%H%M%S}.txt"
def my_print(*args, **kwargs):
    sep = kwargs.get("sep", " "); end = kwargs.get("end", "\n")
    text = sep.join(str(a) for a in args) + end
    sys.stdout.write(text); sys.stdout.flush()
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(text)

# ---------------------------------------------------------------- prep funcs (Cell 2, VERBATIM)
def find_input_sidecar(name, input_root=INPUT_ROOT, source_data_dir=SOURCE_DATA_DIR):
    candidates = [
        source_data_dir / name,
        input_root / name,
        input_root / 'input_images' / name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def sample_key_from_image_name(name):
    stem = Path(str(name).strip()).name
    lowered = stem.lower()
    for ext in ('.ome.tiff', '.ome.tif', '.tiff', '.tif', '.png', '.jpg', '.jpeg'):
        if lowered.endswith(ext):
            stem = stem[:-len(ext)]
            lowered = stem.lower()
            break
    for suffix in ('_oct', '_section'):
        if lowered.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    return stem.lower()


def read_sample_list(path):
    sample_keys = set()
    if path is None:
        return sample_keys
    for raw_line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = raw_line.split('#', 1)[0].strip()
        if not line:
            continue
        for item in re.split(r'[,\s]+', line):
            item = item.strip().strip('"\'')
            if item:
                sample_keys.add(sample_key_from_image_name(item))
    return sample_keys


def filter_image_paths_by_sample_keys(paths, sample_keys):
    if sample_keys is None:
        return list(paths)
    return [path for path in paths if sample_key_from_image_name(path.name) in sample_keys]


def find_roi_table(input_root, source_data_dir):
    return find_input_sidecar(ROI_TABLE_NAME, input_root, source_data_dir)


def resolution_tag(value):
    return f'{value:g}'.replace('.', 'p')


def read_tiff_for_local_copy(path):
    try:
        return tifffile.imread(path)
    except TypeError as exc:
        if 'copy' not in str(exc):
            raise
        with Image.open(path) as image:
            return np.asarray(image)


def squeeze_image_for_local_copy(array):
    array = np.asarray(array)
    array = np.squeeze(array)
    if array.ndim == 2:
        return array
    if array.ndim != 3:
        raise ValueError(f'Expected a 2D or 3D TIFF, got shape {array.shape}.')
    if array.shape[-1] in {1, 3, 4}:
        array = array[:, :, :3] if array.shape[-1] == 4 else array
    elif array.shape[0] in {1, 3, 4} and array.shape[1] > 8 and array.shape[2] > 8:
        array = np.moveaxis(array, 0, -1)
        array = array[:, :, :3] if array.shape[-1] == 4 else array
    else:
        raise ValueError(f'Cannot infer channel axis for shape {array.shape}.')
    if array.shape[-1] == 1:
        return array[:, :, 0]
    return array


def dtype_min_max_for_resize(array):
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        return info.min, info.max
    return 0.0, 1.0


def exact_background_masks_for_resize(array):
    min_value, max_value = dtype_min_max_for_resize(array)
    if array.ndim == 2:
        black = array == min_value
        white = array == max_value
    else:
        black = np.all(array == min_value, axis=-1)
        white = np.all(array == max_value, axis=-1)
    return black, white


def resize_mask_coverage(mask, new_height, new_width):
    mask_image = Image.fromarray((mask.astype(np.uint8) * 255), mode='L')
    resized = mask_image.resize((new_width, new_height), RESAMPLE_LANCZOS)
    return np.asarray(resized, dtype=np.float32) / 255.0


def snap_exact_background_after_resize(resized, black_coverage, white_coverage):
    min_value, max_value = dtype_min_max_for_resize(resized)
    black_pixels = black_coverage >= 0.995
    white_pixels = white_coverage >= 0.995
    if not (black_pixels.any() or white_pixels.any()):
        return resized
    resized = resized.copy()
    if resized.ndim == 2:
        resized[black_pixels] = min_value
        resized[white_pixels] = max_value
    else:
        resized[black_pixels, :] = min_value
        resized[white_pixels, :] = max_value
    return resized


def resize_single_channel_antialias(channel, new_height, new_width):
    original_dtype = channel.dtype
    try:
        resized = Image.fromarray(channel).resize((new_width, new_height), RESAMPLE_LANCZOS)
        return np.asarray(resized).astype(original_dtype, copy=False)
    except Exception:
        channel_float = channel.astype(np.float32, copy=False)
        is_integer = np.issubdtype(original_dtype, np.integer)
        if is_integer:
            info = np.iinfo(original_dtype)
            channel_float = channel_float / max(1, info.max)
        resized = Image.fromarray(channel_float, mode='F').resize((new_width, new_height), RESAMPLE_LANCZOS)
        resized = np.asarray(resized, dtype=np.float32)
        if is_integer:
            resized = np.round(np.clip(resized, 0.0, 1.0) * info.max).astype(original_dtype)
        else:
            resized = resized.astype(original_dtype, copy=False)
        return resized


def resize_array_antialias(array, scale):
    if not RESIZE_IMAGES:
        return array
    height, width = array.shape[:2]
    new_height = max(1, int(round(height * scale)))
    new_width = max(1, int(round(width * scale)))
    if new_height == height and new_width == width:
        return array
    black_mask, white_mask = exact_background_masks_for_resize(array)
    if array.ndim == 2:
        resized = resize_single_channel_antialias(array, new_height, new_width)
    else:
        channels = [resize_single_channel_antialias(array[:, :, c], new_height, new_width) for c in range(array.shape[-1])]
        resized = np.stack(channels, axis=-1).astype(array.dtype, copy=False)
    black_coverage = resize_mask_coverage(black_mask, new_height, new_width)
    white_coverage = resize_mask_coverage(white_mask, new_height, new_width)
    return snap_exact_background_after_resize(resized, black_coverage, white_coverage)


def write_tiff_for_local_copy(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim == 2:
        photometric = 'minisblack'
    elif array.ndim == 3 and array.shape[-1] == 3:
        photometric = 'rgb'
    else:
        raise ValueError(f'Unsupported resized TIFF shape {array.shape}.')
    tifffile.imwrite(path, array, photometric=photometric, bigtiff=array.nbytes > 4_000_000_000)


def roi_strip_role_suffix(stem):
    lowered = stem.lower()
    for suffix in ('_oct', '_section'):
        if lowered.endswith(suffix):
            return stem[:-len(suffix)]
    return stem


def roi_sanitize(value, default='value'):
    text = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value).strip().lower())
    text = text.strip('_.-')
    return text or default


def roi_field(row, name, default=''):
    lowered = {str(key).lower(): value for key, value in row.items()}
    value = lowered.get(name.lower(), default)
    if value is None:
        return default
    return str(value).strip()


def roi_float(row, name, default=None):
    raw = roi_field(row, name, '')
    if raw == '':
        return default
    return float(raw)


def roi_processed_center_px(row, role, axis):
    px = roi_float(row, f'{role}_{axis}_px', None)
    if px is not None:
        return int(round(px * RESIZE_SCALE))
    um = roi_float(row, f'{role}_{axis}_um', None)
    if um is None:
        raise ValueError(f'Missing ROI coordinate {role}_{axis}_px or {role}_{axis}_um')
    return int(round(um / TARGET_RESOLUTION_UM_PER_PIXEL))


def roi_radius_um(row, role):
    radius_um = roi_float(row, f'{role}_radius_um', None)
    if radius_um is not None:
        return radius_um
    radius_px = roi_float(row, f'{role}_radius_px', None)
    if radius_px is None:
        raise ValueError(f'Missing ROI radius {role}_radius_um or {role}_radius_px')
    return radius_px * INPUT_RESOLUTION_UM_PER_PIXEL


def roi_processed_radius_px(row, role):
    return int(round(roi_radius_um(row, role) / TARGET_RESOLUTION_UM_PER_PIXEL))


def roi_image_name(row, role):
    column = 'oct_image' if role == 'oct' else 'he_image'
    value = roi_field(row, column, '')
    if not value:
        raise ValueError(f'Missing {column} in ROI table')
    return Path(value).name


def roi_pair_base(row):
    oct_base = roi_strip_role_suffix(Path(roi_image_name(row, 'oct')).stem)
    he_base = roi_strip_role_suffix(Path(roi_image_name(row, 'he')).stem)
    base = oct_base if oct_base.lower() == he_base.lower() else f'{oct_base}_to_{he_base}'
    return roi_sanitize(base, 'image')


def roi_patch_filename(row, index, role_suffix, pair_radius_px, dx, dy):
    kind = roi_sanitize(roi_field(row, 'kind', 'roi'), 'roi')
    roi_id = roi_sanitize(roi_field(row, 'roi_id', f'{index:04d}'), f'{index:04d}')
    base = roi_pair_base(row)
    return f'roi_{index:02d}_{kind}_{base}_id{roi_id}_r{pair_radius_px}pix_dx{dx:+d}_dy{dy:+d}_{role_suffix}.tiff'


def roi_fill_value(array, role_suffix):
    if role_suffix == 'oct':
        return 0
    if np.issubdtype(array.dtype, np.integer):
        return np.iinfo(array.dtype).max
    return 1.0


def crop_centered_roi_patch(array, center_x, center_y, patch_size, role_suffix):
    array = squeeze_image_for_local_copy(array)
    height, width = array.shape[:2]
    half = patch_size // 2
    left = center_x - half
    top = center_y - half
    src_x0 = max(0, left)
    src_y0 = max(0, top)
    src_x1 = min(width, left + patch_size)
    src_y1 = min(height, top + patch_size)
    dst_x0 = src_x0 - left
    dst_y0 = src_y0 - top
    dst_x1 = dst_x0 + max(0, src_x1 - src_x0)
    dst_y1 = dst_y0 + max(0, src_y1 - src_y0)
    fill = roi_fill_value(array, role_suffix)
    if array.ndim == 2:
        patch = np.full((patch_size, patch_size), fill, dtype=array.dtype)
        patch[dst_y0:dst_y1, dst_x0:dst_x1] = array[src_y0:src_y1, src_x0:src_x1]
    else:
        patch = np.full((patch_size, patch_size, array.shape[-1]), fill, dtype=array.dtype)
        patch[dst_y0:dst_y1, dst_x0:dst_x1, :] = array[src_y0:src_y1, src_x0:src_x1, :]
    dx = center_x - (left + half)
    dy = center_y - (top + half)
    return patch, int(dx), int(dy)


def read_roi_rows(path):
    with Path(path).open('r', newline='', encoding='utf-8-sig') as file:
        return [dict(row) for row in csv.DictReader(file)]


def write_roi_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'roi_id', 'kind', 'role', 'source_image', 'patch_path',
        'center_x_px', 'center_y_px', 'radius_px', 'radius_um',
        'roi_dx_from_patch_center_px', 'roi_dy_from_patch_center_px',
    ]
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_roi_patches_from_table(roi_table_path, processed_image_dir, allowed_sample_keys=None, split_label='training'):
    rows = read_roi_rows(roi_table_path)
    if not rows:
        my_print('ROI table is empty:', roi_table_path)
        return []
    threshold_um = ROI_MIN_RADIUS_PATCH_HALF_FRACTION * (256 * TARGET_RESOLUTION_UM_PER_PIXEL / 2.0)
    my_print(f'Creating ROI patches from {roi_table_path}')
    my_print(f'ROI patch size: {256}px at {TARGET_RESOLUTION_UM_PER_PIXEL:g} um/pixel; minimum radius: {threshold_um:g} um')
    allowed_sample_keys = {str(key).lower() for key in allowed_sample_keys} if allowed_sample_keys is not None else None
    manifest_rows = []
    skipped = 0
    filtered = 0
    for index, row in enumerate(rows, start=1):
        roi_id_for_log = roi_field(row, 'roi_id', f'{index:04d}')
        try:
            if allowed_sample_keys is not None and sample_key_from_image_name(roi_image_name(row, 'oct')) not in allowed_sample_keys:
                filtered += 1
                continue
            oct_radius_um = roi_radius_um(row, 'oct')
            he_radius_um = roi_radius_um(row, 'he')
            if oct_radius_um < threshold_um or he_radius_um < threshold_um:
                skipped += 1
                my_print(f'  skipped ROI {roi_id_for_log}: radius too small for target resolution')
                continue
            oct_path = processed_image_dir / roi_image_name(row, 'oct')
            he_path = processed_image_dir / roi_image_name(row, 'he')
            if not oct_path.exists() or not he_path.exists():
                skipped += 1
                my_print(f'  skipped ROI {roi_id_for_log}: missing processed image')
                continue
            oct_center = (roi_processed_center_px(row, 'oct', 'x'), roi_processed_center_px(row, 'oct', 'y'))
            he_center = (roi_processed_center_px(row, 'he', 'x'), roi_processed_center_px(row, 'he', 'y'))
            oct_radius_px = roi_processed_radius_px(row, 'oct')
            he_radius_px = roi_processed_radius_px(row, 'he')
            pair_radius_px = int(round((oct_radius_px + he_radius_px) / 2.0))
            oct_patch, oct_dx, oct_dy = crop_centered_roi_patch(read_tiff_for_local_copy(oct_path), oct_center[0], oct_center[1], 256, 'oct')
            he_patch, he_dx, he_dy = crop_centered_roi_patch(read_tiff_for_local_copy(he_path), he_center[0], he_center[1], 256, 'section')
            oct_name = roi_patch_filename(row, index, 'oct', pair_radius_px, oct_dx, oct_dy)
            he_name = roi_patch_filename(row, index, 'section', pair_radius_px, he_dx, he_dy)
            oct_dst = processed_image_dir / oct_name
            he_dst = processed_image_dir / he_name
            write_tiff_for_local_copy(oct_dst, oct_patch)
            write_tiff_for_local_copy(he_dst, he_patch)
            for role, source, destination, center, radius_px, radius_um, dx, dy in [
                ('oct', oct_path, oct_dst, oct_center, oct_radius_px, oct_radius_um, oct_dx, oct_dy),
                ('section', he_path, he_dst, he_center, he_radius_px, he_radius_um, he_dx, he_dy),
            ]:
                manifest_rows.append({
                    'roi_id': roi_id_for_log,
                    'kind': roi_field(row, 'kind', ''),
                    'role': role,
                    'source_image': str(source),
                    'patch_path': str(destination),
                    'center_x_px': str(center[0]),
                    'center_y_px': str(center[1]),
                    'radius_px': str(radius_px),
                    'radius_um': f'{radius_um:g}',
                    'roi_dx_from_patch_center_px': str(dx),
                    'roi_dy_from_patch_center_px': str(dy),
                })
        except Exception as exc:
            skipped += 1
            my_print(f'  skipped ROI {roi_id_for_log}: {exc}')
    if manifest_rows:
        write_roi_manifest(processed_image_dir / 'roi_patches_manifest.csv', manifest_rows)
        write_roi_manifest(OUTPUT_DIR / 'roi_patches_manifest.csv', manifest_rows)
    my_print(f'ROI patches written for {split_label}: {len(manifest_rows)} files from {len(manifest_rows) // 2} ROI pairs; skipped rows: {skipped}; filtered rows: {filtered}')
    return manifest_rows


def prepare_local_image(src, dst):
    if dst.exists() and dst.stat().st_size > 0 and dst.stat().st_mtime >= src.stat().st_mtime:
        return 'cached'
    if RESIZE_IMAGES:
        array = squeeze_image_for_local_copy(read_tiff_for_local_copy(src))
        array = resize_array_antialias(array, RESIZE_SCALE)
        write_tiff_for_local_copy(dst, array)
        return 'resized'
    shutil.copy2(src, dst)
    return 'copied'

# ---------------------------------------------------------------- orchestration (Cells 2 body + 4)
def load_cyclegan():
    """Import the embedded model script and inject my_print (notebook injects it pre-exec)."""
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("cyclegan_tiles", here / "cyclegan_tiles.py")
    mod = importlib.util.module_from_spec(spec)
    mod.my_print = my_print
    sys.modules["cyclegan_tiles"] = mod
    spec.loader.exec_module(mod)
    mod.my_print = my_print
    return mod

def run_cmd(cg, argv, label):
    my_print(f"[{datetime.now():%H:%M:%S}] Starting {label}")
    my_print("cyclegan_tiles " + " ".join(map(str, argv)))
    old = sys.argv[:]
    sys.argv = ["cyclegan_tiles", *map(str, argv)]
    t0 = time.time()
    try:
        cg.main()
    finally:
        sys.argv = old
    my_print(f"[{datetime.now():%H:%M:%S}] Finished {label} in {(time.time()-t0)/60:.1f} min")

def prepare_split_and_dataset():
    source_oct = sorted(SOURCE_DATA_DIR.glob("*_oct.tif*"))
    source_section = sorted(SOURCE_DATA_DIR.glob("*_section.tif*"))
    all_files = source_oct + source_section
    all_keys = {sample_key_from_image_name(p.name) for p in all_files}

    train_list = find_input_sidecar(TRAINING_LIST_NAME)
    test_list = find_input_sidecar(TESTING_LIST_NAME)
    raw_train_keys = read_sample_list(train_list)
    test_keys = read_sample_list(test_list)
    if train_list is not None:
        train_keys = raw_train_keys
    elif test_list is not None:
        train_keys = all_keys - test_keys
    else:
        train_keys = all_keys

    train_files = filter_image_paths_by_sample_keys(all_files, train_keys)
    train_oct = filter_image_paths_by_sample_keys(source_oct, train_keys)
    train_section = filter_image_paths_by_sample_keys(source_section, train_keys)
    if not train_oct or not train_section:
        raise ValueError("Training split must contain at least one *_oct and one *_section image.")

    my_print(f"Samples: {len(all_keys)} total | train {len(train_keys)} | test {len(test_keys)}")
    my_print(f"Train OCT files {len(train_oct)} | Train H&E files {len(train_section)}")

    # local processed copies at TARGET_RES (Cell 2: train files only)
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    action = "Resizing/copying" if RESIZE_IMAGES else "Copying"
    my_print(f"{action} {len(train_files)} TIFFs to {PROCESSED_DIR} at {TARGET_RESOLUTION_UM_PER_PIXEL:g} um/pixel (scale {RESIZE_SCALE:.4f})")
    counts = {"cached":0,"copied":0,"resized":0}
    for i, src in enumerate(train_files, 1):
        status = prepare_local_image(src, PROCESSED_DIR / src.name)
        counts[status] = counts.get(status, 0) + 1
        if i % 10 == 0 or i == len(train_files):
            my_print(f"  prepared {i}/{len(train_files)} | {counts}")

    roi_table = find_roi_table(INPUT_ROOT, SOURCE_DATA_DIR)
    if roi_table is not None:
        my_print("ROI table:", roi_table)
        create_roi_patches_from_table(roi_table, PROCESSED_DIR, train_keys, "training")
    else:
        my_print("ROI table: none")
    return train_keys, test_keys

def main():
    my_print("=== reproduce.py: OCT->H&E CycleGAN (Catalyst) ===")
    my_print("RAW_DIR:", INPUT_FOLDER)
    my_print("OUTPUT_DIR:", OUTPUT_FOLDER)
    my_print("PROCESSED_DIR:", PROCESSED_DIR)
    my_print(f"input_res {INPUT_RESOLUTION_UM_PER_PIXEL} -> target_res {TARGET_RESOLUTION_UM_PER_PIXEL} (resize={RESIZE_IMAGES})")
    my_print(f"patch {PATCH_SIZE} batch {BATCH_SIZE} steps {STEPS} lr {LEARNING_RATE} decay_after {DECAY_AFTER}")
    my_print(f"masked_in {MASKED_INSTANCE_NORM} weakly_paired {WEAKLY_PAIRED_SAMPLING} device {DEVICE}")
    my_print(f"background modes: A={A_BACKGROUND_MODE} B={B_BACKGROUND_MODE}")

    prepare_split_and_dataset()
    cg = load_cyclegan()

    latest_ckpt = OUTPUT_DIR / "checkpoints" / "latest.pt"
    train_cmd = [
        "train",
        "--domain_a", str(PROCESSED_DIR), "--domain_b", str(PROCESSED_DIR),
        "--work_dir", str(OUTPUT_DIR),
        "--patch_size", PATCH_SIZE, "--batch_size", BATCH_SIZE,
        "--steps", STEPS, "--lr", LEARNING_RATE, "--decay_after", DECAY_AFTER,
        "--samples_per_epoch", SAMPLES_PER_EPOCH,
        "--save_every", SAMPLES_PER_EPOCH,
        "--preview_every", PREVIEW_EVERY,
        "--full_preview_every", SAMPLES_PER_EPOCH,
        "--cache_gb", CACHE_GB,
        "--max_background_fraction", MAX_BACKGROUND_FRACTION,
        "--a_background_mode", A_BACKGROUND_MODE,
        "--b_background_mode", B_BACKGROUND_MODE,
        "--log_every", "25", "--device", DEVICE,
    ]
    train_cmd.append("--masked_instance_norm" if MASKED_INSTANCE_NORM else "--no_masked_instance_norm")
    train_cmd.append("--weakly_paired_sampling" if WEAKLY_PAIRED_SAMPLING else "--no_weakly_paired_sampling")
    if DEVICE == "cuda":
        train_cmd.append("--amp")
    run_cmd(cg, train_cmd, "CycleGAN training")

    assert latest_ckpt.exists(), f"No checkpoint at {latest_ckpt}"

    if RUN_FINAL_PREDICTION:
        oct_imgs = sorted(PROCESSED_DIR.glob("*_oct.tif*"))
        full_n = sum(1 for p in oct_imgs if not p.name.lower().startswith("roi_"))
        roi_n  = sum(1 for p in oct_imgs if p.name.lower().startswith("roi_"))
        my_print("Final full-image OCT predictions:", full_n, "| ROI:", roi_n)
        if full_n:
            run_cmd(cg, ["predict","--checkpoint",str(latest_ckpt),"--input",str(PROCESSED_DIR),
                "--input_suffixes","_oct.tif,_oct.tiff","--exclude_prefix","roi_",
                "--output",str(PRED_DIR/"oct_to_he_full_images"),"--direction","A2B",
                "--patch_size",PATCH_SIZE,"--overlap",PATCH_SIZE//4,"--batch_size",BATCH_SIZE,
                "--device",DEVICE], "full-image tiled prediction")
        if roi_n:
            run_cmd(cg, ["predict","--checkpoint",str(latest_ckpt),"--input",str(PROCESSED_DIR),
                "--input_suffixes","_oct.tif,_oct.tiff","--include_prefix","roi_",
                "--output",str(PRED_DIR/"oct_to_he_roi"),"--direction","A2B",
                "--patch_size",PATCH_SIZE,"--overlap",PATCH_SIZE//4,"--batch_size",BATCH_SIZE,
                "--device",DEVICE], "ROI tiled prediction")
    my_print(f"[{datetime.now():%H:%M:%S}] DONE")

if __name__ == "__main__":
    main()
