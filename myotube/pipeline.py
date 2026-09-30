"""Shared single-image pipeline core: channel select -> segment -> filter -> measure.

One implementation used by the CLI (run_inference.py, measure_from_masks.py), the
Snakemake aggregate step, and the web app, so every entry point produces identical
rows. Nothing here loads a Cellpose model: ``segment`` takes an already-built model
object and only imports cellpose lazily for the CPU-fallback retry.
"""

import logging

import numpy as np
import pandas as pd

from myotube.config import Config
from myotube.filtering import filter_myotubes
from myotube.io import parse_pixel_size
from myotube.measurement import measure_all_myotubes

logger = logging.getLogger(__name__)

MEASUREMENT_COLUMNS = [
    "image", "group", "label_id", "mean_diameter", "median_diameter",
    "min_diameter", "max_diameter", "std_diameter",
    "length", "area", "aspect_ratio", "n_branches", "unit",
]
SUMMARY_COLUMNS = ["count", "mean", "median", "std", "min", "max"]

# GUI-equivalent Cellpose-SAM settings (auto diameter, flow 0.4, cellprob 0.0).
DEFAULT_FLOW_THRESHOLD = 0.4
DEFAULT_CELLPROB_THRESHOLD = 0.0


# --------------------------------------------------------------------------- #
# Segmentation                                                                 #
# --------------------------------------------------------------------------- #
def select_channel(raw: np.ndarray, channel: int | None = None) -> np.ndarray:
    """Reduce an image to the 2-D plane that is passed to Cellpose.

    ``channel=None`` applies the legacy run_inference.py rule unchanged: a 3-D array
    becomes ``raw[:, :, 0]`` when its last axis is <= 4 long (channels-last), else
    ``raw[0]`` (channels-first); any other ndim is returned as-is.

    ``channel=int`` picks that index along the same axis the legacy rule would use.
    A 2-D image only accepts channel 0. Raises ValueError for an out-of-range
    channel or ndim > 3.
    """
    if channel is None:
        if raw.ndim == 3:
            return raw[:, :, 0] if raw.shape[2] <= 4 else raw[0]
        return raw

    channel = int(channel)
    if raw.ndim > 3:
        raise ValueError(f"Unsupported image with {raw.ndim} dimensions (shape {raw.shape}); "
                         "expected a 2-D image or a 3-D multi-channel image")
    if raw.ndim == 2:
        if channel != 0:
            raise ValueError(f"Channel {channel} requested but the image is single-channel")
        return raw
    if raw.ndim != 3:
        raise ValueError(f"Unsupported image with {raw.ndim} dimensions (shape {raw.shape})")

    channels_last = raw.shape[2] <= 4
    n_channels = raw.shape[2] if channels_last else raw.shape[0]
    if not 0 <= channel < n_channels:
        raise ValueError(f"Channel {channel} out of range: image has {n_channels} channels "
                         f"(shape {raw.shape})")
    return raw[:, :, channel] if channels_last else raw[channel]


def segment(img: np.ndarray, model, diameter: float | None = None,
            flow_threshold: float = DEFAULT_FLOW_THRESHOLD,
            cellprob_threshold: float = DEFAULT_CELLPROB_THRESHOLD) -> np.ndarray:
    """Run Cellpose on one 2-D image and return int32 instance labels.

    ``diameter`` of None or 0 means auto (Cellpose estimates it). If the model raises
    (MPS can hit sporadic index-out-of-bounds errors in flow computation), the image
    is retried once on a fresh CPU model built from ``model.pretrained_model``.
    """
    if diameter is not None and float(diameter) == 0:
        diameter = None
    kwargs = {"diameter": diameter, "flow_threshold": flow_threshold,
              "cellprob_threshold": cellprob_threshold}
    try:
        masks, _flows, _styles = model.eval(img, **kwargs)
    except Exception as e:  # noqa: BLE001 -- any GPU/MPS failure -> CPU retry (legacy behaviour)
        logger.warning(f"  GPU failed ({type(e).__name__}), retrying on CPU...")
        from cellpose.models import CellposeModel
        cpu_model = CellposeModel(gpu=False, pretrained_model=model.pretrained_model)
        masks, _flows, _styles = cpu_model.eval(img, **kwargs)
    return np.asarray(masks).astype(np.int32)


# --------------------------------------------------------------------------- #
# Filter + measure                                                             #
# --------------------------------------------------------------------------- #
def _empty_measurements() -> pd.DataFrame:
    return pd.DataFrame(columns=MEASUREMENT_COLUMNS)


def analyze(masks: np.ndarray, config: Config, pixel_size: float, unit: str,
            image_name: str, group: str) -> tuple[pd.DataFrame, np.ndarray, list[dict]]:
    """Filter raw instance masks to myotubes and measure their diameters.

    Returns ``(df, filtered_labels, measurements)`` where ``df`` has exactly
    MEASUREMENT_COLUMNS (one row per measured myotube), ``filtered_labels`` is the
    relabelled myotube mask, and ``measurements`` is the raw per-myotube dict list
    (including the private ``_skeleton_path`` etc. keys used for overlays).
    Empty input or nothing surviving the filter gives an empty df, an all-zero
    label image and ``[]``.
    """
    n_raw = masks.max()
    if n_raw == 0:
        return _empty_measurements(), np.zeros_like(masks), []

    filtered = filter_myotubes(masks, config, pixel_size)
    n_filtered = filtered.max()
    logger.info(f"  After filtering: {n_filtered} myotubes (from {n_raw} raw)")
    if n_filtered == 0:
        logger.warning("  No myotubes remaining after filtering")
        return _empty_measurements(), np.zeros_like(filtered), []

    measurements = measure_all_myotubes(filtered, config, pixel_size, unit)

    rows = []
    for m in measurements:
        row = {"image": image_name, "group": group}
        for col in MEASUREMENT_COLUMNS:
            if col not in ("image", "group"):
                row[col] = m.get(col, 0)
        rows.append(row)

    return pd.DataFrame(rows, columns=MEASUREMENT_COLUMNS), filtered, measurements


def resolve_pixel_size(path: str, user_value: float | None,
                       override: bool = False) -> tuple[float, str]:
    """Pixel size (um/px) and unit for an image.

    ``override=True`` with a user value forces that value. Otherwise the file
    metadata wins and ``user_value`` is only the fallback (parse_pixel_size).
    """
    if override and user_value is not None:
        logger.info(f"Using user pixel size (metadata overridden): {user_value} um/px")
        return float(user_value), "um"
    return parse_pixel_size(str(path), user_value)


def summarize_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Per-group summary of mean_diameter over valid (> 0) rows.

    Same as the original inline block: agg order count, mean, median, std, min,
    max, rounded to 2 dp; single-row groups keep a NaN std. Empty -> empty frame
    with SUMMARY_COLUMNS and index name "group".
    """
    valid = df[df["mean_diameter"] > 0] if len(df) else df
    if len(valid) == 0:
        summary = pd.DataFrame(columns=SUMMARY_COLUMNS)
        summary.index.name = "group"
        return summary
    return valid.groupby("group")["mean_diameter"].agg(SUMMARY_COLUMNS).round(2)


# --------------------------------------------------------------------------- #
# Physical-unit parameter helpers (for UIs that speak um, not px)              #
# --------------------------------------------------------------------------- #
def config_from_physical(pixel_size: float, min_area_um2: float, min_aspect_ratio: float,
                         min_length_um: float, max_circularity: float, min_solidity: float,
                         num_diameter_samples: int, prune_length_um: float) -> Config:
    """Build a Config from physical-unit filter/measurement parameters."""
    if pixel_size is None or pixel_size <= 0:
        raise ValueError(f"pixel_size must be positive, got {pixel_size}")
    return Config(
        min_object_area=round(float(min_area_um2) / float(pixel_size) ** 2),
        min_aspect_ratio=float(min_aspect_ratio),
        min_length_um=float(min_length_um),
        max_circularity=float(max_circularity),
        min_solidity=float(min_solidity),
        num_diameter_samples=int(num_diameter_samples),
        skeleton_prune_length=max(1, round(float(prune_length_um) / float(pixel_size))),
    )


def physical_defaults(pixel_size: float = 0.65) -> dict[str, float]:
    """Config() filter/measurement defaults expressed in physical units.

    Keys match config_from_physical's keyword arguments, so
    ``config_from_physical(ps, **physical_defaults(ps))`` reproduces the defaults.
    """
    c = Config()
    return {
        "min_area_um2": round(c.min_object_area * pixel_size ** 2, 6),
        "min_aspect_ratio": c.min_aspect_ratio,
        "min_length_um": c.min_length_um,
        "max_circularity": c.max_circularity,
        "min_solidity": c.min_solidity,
        "num_diameter_samples": c.num_diameter_samples,
        "prune_length_um": round(c.skeleton_prune_length * pixel_size, 6),
    }


# --------------------------------------------------------------------------- #
# Display                                                                      #
# --------------------------------------------------------------------------- #
def percentile_stretch(img: np.ndarray, lo: float = 1.0, hi: float = 99.8) -> np.ndarray:
    """Contrast-stretch to float64 [0, 1] between the lo/hi percentiles (display only)."""
    arr = np.asarray(img, dtype=np.float64)
    if arr.size == 0:
        return arr
    p_lo, p_hi = np.percentile(arr, [lo, hi])
    if p_hi <= p_lo:
        p_lo, p_hi = float(arr.min()), float(arr.max())
        if p_hi <= p_lo:
            return np.zeros_like(arr)
    return np.clip((arr - p_lo) / (p_hi - p_lo), 0.0, 1.0)
