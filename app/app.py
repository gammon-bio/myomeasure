"""MyoMeasure web app (Gradio 6.x).

Drag in a TIFF -> Cellpose-SAM (cpsam) segmentation -> filtering -> diameter
measurement -> overlay.  Batch tab processes many TIFFs and returns a zip.

Runs from either layout:
  * repo layout   : <repo>/app/app.py   (myotube/ lives in the parent directory)
  * Space layout  : <space>/app.py      (myotube/ copied next to app.py)

Environment variables
  MYOMEASURE_FAKE_SEG=1        stub segmenter (threshold + label); never imports cellpose
  MYOMEASURE_DEVICE=auto|cpu|mps|cuda
  SPACE_ID                     set by Hugging Face; model is then loaded at import (ZeroGPU)
  MYOMEASURE_PRELOAD=1         load the model at startup locally (no slow first click)
  GRADIO_SERVER_PORT / GRADIO_SERVER_NAME   standard Gradio port / bind address
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Make `myotube` importable in both layouts
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
try:
    import myotube  # noqa: F401
except ImportError:
    for _cand in (_HERE, _HERE.parent):
        if (_cand / "myotube").is_dir():
            sys.path.insert(0, str(_cand))
            break

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
import gradio as gr  # noqa: E402

from myotube import pipeline  # noqa: E402
from myotube.pipeline import (  # noqa: E402
    MEASUREMENT_COLUMNS,
    SUMMARY_COLUMNS,
    DEFAULT_FLOW_THRESHOLD,
    DEFAULT_CELLPROB_THRESHOLD,
)

try:  # ZeroGPU decorator; harmless no-op when unavailable
    import spaces  # type: ignore

    _gpu_decorator = spaces.GPU
except Exception:  # pragma: no cover

    def _gpu_decorator(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def deco(fn):
            return fn

        return deco


logger = logging.getLogger("myomeasure.app")

# ---------------------------------------------------------------------------
# Constants (edit here)
# ---------------------------------------------------------------------------
APP_VERSION = "1.0.0-web"
SPACE_ID = "gammon-bio/myomeasure"
MODEL_NAME = "cpsam"
MAX_PIXELS = 40_000_000            # reject larger images (gr.Error)
QUEUE_CONCURRENCY = 2
QUEUE_MAX_SIZE = 20
MAX_FILE_SIZE = "300mb"
MAX_BATCH_FILES = 50
DEFAULT_PIXEL_SIZE = 0.65          # um/px; ONLY for expressing filter defaults (never a silent fallback)
DEFAULT_GROUP_REGEX = r"^(.*?)_f\d+"
FAKE_SEG = os.environ.get("MYOMEASURE_FAKE_SEG", "") == "1"
ON_SPACE = bool(os.environ.get("SPACE_ID"))
DEVICE = os.environ.get("MYOMEASURE_DEVICE", "auto").lower()
CHANNEL_CHOICES = ["auto", "0", "1", "2", "3"]
# Example TIFFs staged next to app.py by scripts/build_space.sh --demo (optional)
EXAMPLE_FILES = sorted(p for p in (Path(__file__).resolve().parent / "examples").glob("*.tif*"))

# number of GPU-function calls made (tests assert re-measure does not move this)
GPU_CALLS = 0

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
PARAM_KEYS = [
    "diameter", "flow_threshold", "cellprob_threshold", "channel",
    "pixel_size", "override",
    "min_area_um2", "min_aspect_ratio", "min_length_um", "max_circularity", "min_solidity",
    "num_diameter_samples", "prune_length_um",
]
SEG_KEYS = ["channel", "diameter", "flow_threshold", "cellprob_threshold"]


def default_params() -> dict:
    phys = pipeline.physical_defaults(DEFAULT_PIXEL_SIZE)
    return {
        "diameter": 0.0,
        "flow_threshold": DEFAULT_FLOW_THRESHOLD,
        "cellprob_threshold": DEFAULT_CELLPROB_THRESHOLD,
        "channel": "auto",
        "pixel_size": None,         # empty -> read from file; never a silent default
        "override": False,
        "min_area_um2": phys["min_area_um2"],
        "min_aspect_ratio": phys["min_aspect_ratio"],
        "min_length_um": phys["min_length_um"],
        "max_circularity": phys["max_circularity"],
        "min_solidity": phys["min_solidity"],
        "num_diameter_samples": phys["num_diameter_samples"],
        "prune_length_um": phys["prune_length_um"],
    }


def params_from_values(vals) -> dict:
    vals = list(vals)
    if len(vals) != len(PARAM_KEYS):
        raise ValueError(f"expected {len(PARAM_KEYS)} parameter values, got {len(vals)}")
    p = dict(zip(PARAM_KEYS, vals))
    d = default_params()
    for k, v in list(p.items()):
        if v is None:
            p[k] = d[k]
    p["channel"] = str(p["channel"])
    p["override"] = bool(p["override"])
    p["num_diameter_samples"] = int(p["num_diameter_samples"])
    return p


def _channel_arg(p: dict):
    c = str(p.get("channel", "auto")).strip().lower()
    return None if c in ("auto", "", "none") else int(c)


def _seg_key(path: str, p: dict) -> tuple:
    try:
        size = os.path.getsize(path)
    except OSError:
        size = -1
    return (str(path), size) + tuple(p[k] for k in SEG_KEYS)


# ---------------------------------------------------------------------------
# Model (lazy, once)
# ---------------------------------------------------------------------------
_MODEL = None


def _load_model():
    """Return the cached Cellpose-SAM model, loading it on first use."""
    global _MODEL
    if _MODEL is None:
        from cellpose import models  # lazy: never imported under FAKE_SEG

        if DEVICE == "cpu":
            _MODEL = models.CellposeModel(gpu=False, pretrained_model=MODEL_NAME)
        elif DEVICE in ("mps", "cuda"):
            import torch

            _MODEL = models.CellposeModel(
                gpu=True, pretrained_model=MODEL_NAME, device=torch.device(DEVICE)
            )
        else:
            _MODEL = models.CellposeModel(gpu=True, pretrained_model=MODEL_NAME)
    return _MODEL


PRELOAD = os.environ.get("MYOMEASURE_PRELOAD") == "1"

if (ON_SPACE or PRELOAD) and not FAKE_SEG:  # ZeroGPU wants the model on cuda at import time
    _load_model()


def _fake_segment(img: np.ndarray, **_kw) -> np.ndarray:
    """Stub segmenter for tests/demos: smooth, Otsu threshold, connected components."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    from skimage.measure import label

    a = np.asarray(img, dtype=np.float64)
    a = ndi.gaussian_filter(a, 2.0)
    if a.max() == a.min():
        return np.zeros(a.shape, dtype=np.int32)
    return label(a > threshold_otsu(a)).astype(np.int32)


# ---------------------------------------------------------------------------
# GPU function (one call per image)
# ---------------------------------------------------------------------------
def _gpu_duration(img, *args, **kwargs) -> int:
    n = int(np.asarray(img).size)
    if n <= 4_000_000:
        return 20
    if n <= 16_000_000:
        return 40
    return 90


def _segment_body(img, diameter, flow_threshold, cellprob_threshold):
    global GPU_CALLS
    GPU_CALLS += 1
    diameter = None if not diameter else float(diameter)
    if FAKE_SEG:
        return _fake_segment(img)
    return pipeline.segment(
        img, _load_model(), diameter=diameter,
        flow_threshold=float(flow_threshold), cellprob_threshold=float(cellprob_threshold),
    )


@_gpu_decorator(duration=_gpu_duration)
def segment_gpu(img, diameter, flow_threshold, cellprob_threshold):
    """GPU entry point. Runs Cellpose-SAM on one 2-D image, returns int32 labels."""
    return _segment_body(img, diameter, flow_threshold, cellprob_threshold)


# ---------------------------------------------------------------------------
# Image / pixel-size helpers
# ---------------------------------------------------------------------------
def _path_of(f) -> str:
    if f is None:
        raise gr.Error("Upload a TIFF file first.")
    if isinstance(f, (str, os.PathLike)):
        return str(f)
    name = getattr(f, "name", None) or getattr(f, "path", None)
    if name:
        return str(name)
    raise gr.Error("Could not read the uploaded file path.")


def _check_tiff(path: str):
    if Path(path).suffix.lower() not in (".tif", ".tiff"):
        raise gr.Error(f"{Path(path).name}: only .tif/.tiff files are supported. "
                       "Convert VSI files locally with convert_vsi_to_tiff.py first.")


def load_channel_image(path: str, channel) -> np.ndarray:
    """Read a TIFF and select the segmentation channel as a 2-D array."""
    _check_tiff(path)
    try:
        raw = tifffile.imread(path)
    except Exception as e:
        raise gr.Error(f"Could not read {Path(path).name} as a TIFF: {e}")
    try:
        img = pipeline.select_channel(raw, channel)
    except ValueError as e:
        raise gr.Error(f"{Path(path).name}: {e}")
    if img.ndim != 2:
        raise gr.Error(f"{Path(path).name}: expected a 2-D image after channel selection, got shape {img.shape}.")
    if img.size > MAX_PIXELS:
        raise gr.Error(f"{Path(path).name}: {img.size / 1e6:.1f} MP exceeds the {MAX_PIXELS / 1e6:.0f} MP limit. "
                       "Downsample or crop the image first.")
    return img


def resolve_scale(path: str, p: dict) -> tuple[float, str]:
    """Return (um_per_px, human-readable source)."""
    user = float(p.get("pixel_size") or 0.0) or None
    if p.get("override") and user:
        px, _ = pipeline.resolve_pixel_size(path, user, override=True)
        return float(px), "user override"
    px, unit = pipeline.resolve_pixel_size(path, None, override=False)
    if unit == "um":
        return float(px), "file metadata"
    if user:
        return float(user), "user-entered (no calibration in file)"
    raise gr.Error(f"No pixel-size calibration found in {Path(path).name}. "
                   "Enter the pixel size (um/px) and tick 'override file metadata'.")


def _tiff_info(path: str, p: dict) -> str:
    px, src = resolve_scale(path, p)
    return f"**{Path(path).name}** -- pixel size {px:.4f} um/px ({src})"


def show_file_info(f, *vals):
    if f is None:
        return "No file loaded."
    path = _path_of(f)
    try:
        return _tiff_info(path, params_from_values(vals))
    except Exception as e:
        return f"Could not read file: {e}"


# ---------------------------------------------------------------------------
# Core per-image work
# ---------------------------------------------------------------------------
def measure_masks(masks, p: dict, px: float, image_name: str, group: str):
    cfg = pipeline.config_from_physical(
        px, p["min_area_um2"], p["min_aspect_ratio"], p["min_length_um"],
        p["max_circularity"], p["min_solidity"], p["num_diameter_samples"], p["prune_length_um"],
    )
    return pipeline.analyze(masks, cfg, px, "um", image_name, group)


def _overlay_png(img, labels, measurements, px) -> bytes:
    from myotube.visualization import render_overlay, overlay_png_bytes

    fig = render_overlay(pipeline.percentile_stretch(img), labels, measurements, pixel_size=px)
    return overlay_png_bytes(fig)


def _png_to_array(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def count_measured(df: pd.DataFrame) -> tuple[int, int]:
    """(n measured, n failed): measured = mean_diameter > 0; failed rows have mean_diameter == 0."""
    if not len(df):
        return 0, 0
    n_ok = int((df["mean_diameter"] > 0).sum())
    return n_ok, int(len(df) - n_ok)


def _summary_md(df: pd.DataFrame, px: float, src: str, n_raw: int) -> str:
    valid = df[df["mean_diameter"] > 0] if len(df) else df
    n_ok, n_fail = count_measured(df)
    lines = [f"**{n_ok} myotubes measured** ({n_raw} objects segmented, "
             f"{n_raw - len(df)} removed by filters, {n_fail} failed measurement)"]
    if len(valid):
        lines.append(f"- mean diameter: {valid['mean_diameter'].mean():.2f} um; "
                     f"median: {valid['mean_diameter'].median():.2f} um "
                     f"(per-myotube values, descriptive only)")
    lines.append(f"- pixel size used: {px:.4f} um/px ({src})")
    lines.append("- Reminder: the well is the experimental unit; do not run hypothesis tests on pooled per-myotube values.")
    return "\n".join(lines)


def _display_df(df: pd.DataFrame) -> pd.DataFrame:
    return df.round(2) if len(df) else pd.DataFrame(columns=MEASUREMENT_COLUMNS)


def _run_measure_and_render(path, p, img, masks, group):
    px, src = resolve_scale(path, p)
    df, filt, meas = measure_masks(masks, p, px, Path(path).name, group)
    png = _overlay_png(img, filt, meas, px)
    n_raw = int(len(np.unique(masks)) - (1 if (masks == 0).any() else 0))
    return df, png, px, src, n_raw


def segment_and_measure(f, *vals_and_state):
    """'Segment + measure' button: calls the GPU function once."""
    *vals, cache = vals_and_state
    path = _path_of(f)
    p = params_from_values(vals)
    resolve_scale(path, p)  # fail early (before any GPU time) if uncalibrated
    img = load_channel_image(path, _channel_arg(p))
    masks = segment_gpu(img, p["diameter"], p["flow_threshold"], p["cellprob_threshold"])
    masks = np.asarray(masks)
    group = Path(path).stem
    df, png, px, src, n_raw = _run_measure_and_render(path, p, img, masks, group)
    new_cache = {"key": _seg_key(path, p), "masks": masks, "img": img}
    return (_png_to_array(png), _display_df(df), _summary_md(df, px, src, n_raw),
            _tiff_info(path, p), new_cache)


def remeasure(f, *vals_and_state):
    """'Re-measure' button: CPU only, reuses cached masks. Never calls the GPU function."""
    *vals, cache = vals_and_state
    path = _path_of(f)
    p = params_from_values(vals)
    if not cache or cache.get("key") != _seg_key(path, p):
        raise gr.Error("No cached segmentation for this file + segmentation settings. "
                       "Click 'Segment + measure' first (segmentation parameters or file changed).")
    group = Path(path).stem
    df, png, px, src, n_raw = _run_measure_and_render(path, p, cache["img"], cache["masks"], group)
    return (_png_to_array(png), _display_df(df), _summary_md(df, px, src, n_raw),
            _tiff_info(path, p), cache)


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------
def derive_group_name(stem: str, mode: str, regex: str, single_group: str) -> str:
    if mode == "single group":
        return (single_group or "group").strip() or "group"
    try:
        m = re.match(regex or DEFAULT_GROUP_REGEX, stem)
    except re.error as e:
        raise gr.Error(f"Invalid group regex: {e}")
    if m:
        return m.group(1) if m.groups() else m.group(0)
    return stem


def _git_sha() -> str:
    v = _HERE / "VERSION"
    if v.exists():
        try:
            return v.read_text().strip().split()[0]
        except Exception:
            pass
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(_HERE),
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _cellpose_version() -> str:
    try:
        from importlib.metadata import version

        return version("cellpose")
    except Exception:
        return "not installed"


README_TXT = """MyoMeasure batch output
=======================

Files
-----
measurements.csv   one row per myotube (after filtering)
group_summary.csv  per-group count/mean/median/std/min/max of per-myotube mean diameter
overlays/          <stem>_overlay.png, segmentation + diameter overlay per image
params.json        every parameter, versions, timestamp, per-image pixel size + source, errors

measurements.csv columns
------------------------
image            source file name
group            group label (from filename regex or the single-group text)
label_id         object id in the label image
mean_diameter    mean of the perpendicular-ray diameter samples along the skeleton (unit column)
median_diameter, min_diameter, max_diameter, std_diameter   same samples, other statistics
length           skeleton length (unit column)
area             object area (unit^2, as measured)
aspect_ratio     major/minor axis ratio
n_branches       skeleton branch count
unit             length unit ("um")

IMPORTANT
---------
The well is the experimental unit -- aggregate per well before any hypothesis test;
do not test pooled per-myotube values (pseudoreplication). group_summary.csv is
descriptive only. Groups derived from file names must be checked by you.
"""


def batch_handler(files, *vals_and_rest, progress=gr.Progress()):
    """Generator: yields (zip_path, results_df, summary_df, status_md) as images finish."""
    vals = list(vals_and_rest[: len(PARAM_KEYS)])
    group_mode, group_regex, single_group = vals_and_rest[len(PARAM_KEYS):len(PARAM_KEYS) + 3]
    p = params_from_values(vals)
    if not files:
        raise gr.Error("Upload one or more TIFF files.")
    paths = [_path_of(f) for f in files]
    if len(paths) > MAX_BATCH_FILES:
        raise gr.Error(f"At most {MAX_BATCH_FILES} files per batch (got {len(paths)}).")

    out_dir = Path(tempfile.mkdtemp(prefix="myomeasure_batch_"))
    overlays = {}
    frames, errors, per_image = [], [], {}
    ch = _channel_arg(p)

    def status(i, cur=""):
        msg = f"Processed {i}/{len(paths)} image(s); {len(errors)} error(s)."
        if cur:
            msg += f" Now: {cur}"
        if errors:
            msg += "\n\nErrors:\n" + "\n".join(f"- {e['image']}: {e['error']}" for e in errors)
        return msg

    def current():
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=MEASUREMENT_COLUMNS)
        return df, pipeline.summarize_groups(df)

    for i, path in enumerate(progress.tqdm(paths, desc="Images") if hasattr(progress, "tqdm") else paths):
        name = Path(path).name
        stem = Path(path).stem
        try:
            px, src = resolve_scale(path, p)  # fail before any GPU time if uncalibrated
            img = load_channel_image(path, ch)
            masks = np.asarray(segment_gpu(img, p["diameter"], p["flow_threshold"], p["cellprob_threshold"]))
            group = derive_group_name(stem, group_mode, group_regex, single_group)
            df, filt, meas = measure_masks(masks, p, px, name, group)
            overlays[f"overlays/{stem}_overlay.png"] = _overlay_png(img, filt, meas, px)
            frames.append(df)
            per_image[name] = {"pixel_size_um_per_px": px, "pixel_size_source": src,
                               "group": group, "n_myotubes": count_measured(df)[0],
                               "n_failed": count_measured(df)[1]}
        except Exception as e:  # keep going; record the failure
            errors.append({"image": name, "error": f"{type(e).__name__}: {e}"})
        rdf, sdf = current()
        yield None, _display_df(rdf), sdf.reset_index() if len(sdf) else sdf, status(i + 1)

    rdf, sdf = current()
    params_json = {
        "parameters": p,
        "group_mode": group_mode,
        "group_regex": group_regex,
        "single_group_label": single_group,
        "app_version": APP_VERSION,
        "git_sha": _git_sha(),
        "cellpose_version": _cellpose_version(),
        "model": MODEL_NAME,
        "segmenter": "fake-threshold-stub" if FAKE_SEG else "cellpose-sam",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "images": per_image,
        "errors": errors,
    }
    zip_path = out_dir / "myomeasure_results.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("measurements.csv", rdf.to_csv(index=False))
        z.writestr("group_summary.csv", sdf.to_csv() if len(sdf) else ",".join(["group"] + SUMMARY_COLUMNS) + "\n")
        for arc, data in overlays.items():
            z.writestr(arc, data)
        z.writestr("params.json", json.dumps(params_json, indent=2, default=str))
        z.writestr("README.txt", README_TXT)
    yield (str(zip_path), _display_df(rdf), sdf.reset_index() if len(sdf) else sdf,
           status(len(paths)) + "\n\nDone -- download the zip below.")


# ---------------------------------------------------------------------------
# Public API wrappers: gradio names API parameters after the function signature
# ---------------------------------------------------------------------------
def api_segment_and_measure(file, diameter=0.0, flow_threshold=DEFAULT_FLOW_THRESHOLD,
                            cellprob_threshold=DEFAULT_CELLPROB_THRESHOLD, channel="auto",
                            pixel_size_um=None, override_metadata=False,
                            min_area_um2=None, min_aspect_ratio=None, min_length_um=None,
                            max_circularity=None, min_solidity=None,
                            diameter_samples=None, prune_length_um=None, cache=None):
    return segment_and_measure(file, diameter, flow_threshold, cellprob_threshold, channel,
                               pixel_size_um, override_metadata, min_area_um2, min_aspect_ratio,
                               min_length_um, max_circularity, min_solidity, diameter_samples,
                               prune_length_um, cache)


def api_remeasure(file, diameter=0.0, flow_threshold=DEFAULT_FLOW_THRESHOLD,
                  cellprob_threshold=DEFAULT_CELLPROB_THRESHOLD, channel="auto",
                  pixel_size_um=None, override_metadata=False,
                  min_area_um2=None, min_aspect_ratio=None, min_length_um=None,
                  max_circularity=None, min_solidity=None,
                  diameter_samples=None, prune_length_um=None, cache=None):
    return remeasure(file, diameter, flow_threshold, cellprob_threshold, channel,
                     pixel_size_um, override_metadata, min_area_um2, min_aspect_ratio,
                     min_length_um, max_circularity, min_solidity, diameter_samples,
                     prune_length_um, cache)


def api_batch(files, diameter=0.0, flow_threshold=DEFAULT_FLOW_THRESHOLD,
              cellprob_threshold=DEFAULT_CELLPROB_THRESHOLD, channel="auto",
              pixel_size_um=None, override_metadata=False,
              min_area_um2=None, min_aspect_ratio=None, min_length_um=None,
              max_circularity=None, min_solidity=None,
              diameter_samples=None, prune_length_um=None,
              group_mode="from filename regex", group_regex=DEFAULT_GROUP_REGEX,
              single_group="group", progress=gr.Progress()):
    yield from batch_handler(files, diameter, flow_threshold, cellprob_threshold, channel,
                             pixel_size_um, override_metadata, min_area_um2, min_aspect_ratio,
                             min_length_um, max_circularity, min_solidity, diameter_samples,
                             prune_length_um, group_mode, group_regex, single_group,
                             progress=progress)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def _citation_text() -> str:
    for cand in (_HERE / "CITATION.cff", _HERE.parent / "CITATION.cff"):
        if cand.exists():
            try:
                import yaml

                c = yaml.safe_load(cand.read_text())
                authors = ", ".join(f"{a.get('family-names', '')} {str(a.get('given-names', ''))[:1]}"
                                    for a in c.get("authors", []))
                return (f"{authors}. {c.get('title')}. Version {c.get('version')} "
                        f"({c.get('date-released')}). {c.get('repository-code')}")
            except Exception:
                pass
    return "See CITATION.cff in the repository: https://github.com/gammon-bio/myomeasure"


ABOUT_MD = f"""
### Run it yourself

[![Duplicate this Space](https://huggingface.co/datasets/huggingface/badges/resolve/main/duplicate-this-space-sm.svg)](https://huggingface.co/spaces/{SPACE_ID}?duplicate=true)

Duplicate the Space to run on your own hardware/quota, or install locally:
`pip install -r requirements.txt` from the repository
(<https://github.com/gammon-bio/myomeasure>) and run `python app/app.py`.

**Batch from a script** (`pip install gradio_client`):

```python
from gradio_client import Client, handle_file
client = Client("{SPACE_ID}")          # sign in / pass hf_token=... to use your own quota
zip_path, table, summary, status = client.predict(
    files=[handle_file("ctrlA_f1.tif"), handle_file("ctrlA_f2.tif")],
    diameter=0, flow_threshold=0.4, cellprob_threshold=0.0, channel="auto",
    pixel_size_um=0.65, override_metadata=True,      # or None to read from file metadata
    group_mode="from filename regex", group_regex=r"^(.*?)_f\\d+", single_group="group",
    api_name="/batch",
)
# zip_path -> local results zip; client.view_api() lists all parameter names
```

**VSI files:** this web app takes TIFF only. Convert VSI locally first with
`convert_vsi_to_tiff.py` (repository root), then upload the TIFFs.

**Privacy:** uploads are temporary and are not stored after your session.

**Quota:** GPU time is billed to *your own* Hugging Face ZeroGPU quota (sign in to use it).

**Statistics:** the well is the experimental unit. Aggregate per well before any hypothesis test.

**Citation:** {_citation_text()}
"""


def build_demo() -> gr.Blocks:
    d = default_params()
    with gr.Blocks(title="MyoMeasure") as demo:
        gr.Markdown("# MyoMeasure\nMyotube diameter measurement: Cellpose-SAM segmentation + "
                    "skeleton-based perpendicular ray-casting. TIFF input.")

        def param_block():
            """Create the parameter widgets; return them in PARAM_KEYS order."""
            w = {}
            with gr.Accordion("Segmentation", open=False):
                w["diameter"] = gr.Number(d["diameter"], label="Diameter (px; 0 = auto)", minimum=0)
                w["flow_threshold"] = gr.Slider(0.0, 3.0, d["flow_threshold"], step=0.05, label="Flow threshold")
                w["cellprob_threshold"] = gr.Slider(-6.0, 6.0, d["cellprob_threshold"], step=0.1,
                                                    label="Cell probability threshold")
                w["channel"] = gr.Dropdown(CHANNEL_CHOICES, value=d["channel"], label="Channel")
            with gr.Accordion("Scale", open=False):
                w["pixel_size"] = gr.Number(d["pixel_size"], label="Pixel size (um/px; empty = read from file)", minimum=0)
                w["override"] = gr.Checkbox(d["override"], label="Override file metadata with this value")
            with gr.Accordion("Filters (physical units)", open=False):
                w["min_area_um2"] = gr.Number(d["min_area_um2"], label="Min area (um^2)", minimum=0)
                w["min_aspect_ratio"] = gr.Number(d["min_aspect_ratio"], label="Min aspect ratio", minimum=0)
                w["min_length_um"] = gr.Number(d["min_length_um"], label="Min length (um)", minimum=0)
                w["max_circularity"] = gr.Slider(0.0, 1.0, d["max_circularity"], step=0.01, label="Max circularity")
                w["min_solidity"] = gr.Slider(0.0, 1.0, d["min_solidity"], step=0.01, label="Min solidity")
            with gr.Accordion("Measurement", open=False):
                w["num_diameter_samples"] = gr.Slider(3, 25, d["num_diameter_samples"], step=2,
                                                      label="Diameter samples per myotube")
                w["prune_length_um"] = gr.Number(d["prune_length_um"], label="Skeleton prune length (um)", minimum=0)
            return [w[k] for k in PARAM_KEYS]

        with gr.Tabs():
            with gr.Tab("Try one image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        f1 = gr.File(label="TIFF image", file_types=[".tif", ".tiff"], file_count="single")
                        info = gr.Markdown("No file loaded.")
                        if EXAMPLE_FILES:
                            gr.Examples(examples=[[str(e)] for e in EXAMPLE_FILES], inputs=[f1],
                                        label="Example image (C2C12 myotubes, MF-20, 10X, 0.65 um/px)")
                        s_params = param_block()
                        with gr.Row():
                            btn_seg = gr.Button("Segment + measure", variant="primary")
                            btn_rem = gr.Button("Re-measure")
                        btn_copy = gr.Button("Use these settings for batch")
                    with gr.Column(scale=2):
                        out_img = gr.Image(label="Overlay", type="numpy", interactive=False)
                        out_sum = gr.Markdown()
                        out_df = gr.Dataframe(label="Per-myotube measurements", interactive=False, wrap=False)
                cache = gr.State(None)
                f1.change(show_file_info, [f1] + s_params, info, api_name=False)
                btn_seg.click(api_segment_and_measure, [f1] + s_params + [cache],
                              [out_img, out_df, out_sum, info, cache], api_name="segment_and_measure")
                btn_rem.click(api_remeasure, [f1] + s_params + [cache],
                              [out_img, out_df, out_sum, info, cache], api_name="remeasure")

            with gr.Tab("Batch"):
                f2 = gr.File(label="TIFF images", file_types=[".tif", ".tiff"], file_count="multiple")
                b_params = param_block()
                with gr.Row():
                    g_mode = gr.Radio(["from filename regex", "single group"], value="from filename regex",
                                      label="Group assignment")
                    g_regex = gr.Textbox(DEFAULT_GROUP_REGEX,
                                         label="Filename regex (group 1 = group; no match -> file stem)")
                    g_single = gr.Textbox("group", label="Single group label")
                btn_batch = gr.Button("Run batch", variant="primary")
                b_status = gr.Markdown()
                b_zip = gr.File(label="Results zip (measurements.csv, group_summary.csv, overlays, params.json)")
                b_sum = gr.Dataframe(label="Group summary (descriptive; aggregate per well before testing)",
                                     interactive=False)
                b_df = gr.Dataframe(label="Results so far", interactive=False)
                btn_batch.click(api_batch, [f2] + b_params + [g_mode, g_regex, g_single],
                                [b_zip, b_df, b_sum, b_status], api_name="batch")
                btn_copy.click(lambda *v: list(v), s_params, b_params, api_name=False)

            with gr.Tab("About / run it yourself"):
                gr.Markdown(ABOUT_MD)

    demo.queue(default_concurrency_limit=QUEUE_CONCURRENCY, max_size=QUEUE_MAX_SIZE)
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(max_file_size=MAX_FILE_SIZE)
