"""Core pipeline tests (no cellpose, no torch, no model loading).

Golden equivalence: myotube.pipeline.analyze must reproduce the frozen pre-refactor
run_inference.process_single logic (tests/fixtures/legacy_process.py) row for row.
Also covers channel selection, segment() kwargs + CPU fallback with a fake model,
pixel-size override, physical-unit param helpers, summarize_groups, and overlays.
"""

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

# tests/ (no __init__.py) is put on sys.path by pytest's default rootdir import mode.
from fixtures.legacy_process import legacy_process, legacy_summary
from matplotlib.figure import Figure
from pandas.testing import assert_frame_equal
from skimage.draw import disk

from myotube import pipeline
from myotube.config import Config
from myotube.pipeline import (
    DEFAULT_CELLPROB_THRESHOLD,
    DEFAULT_FLOW_THRESHOLD,
    MEASUREMENT_COLUMNS,
    SUMMARY_COLUMNS,
    analyze,
    config_from_physical,
    percentile_stretch,
    physical_defaults,
    resolve_pixel_size,
    segment,
    select_channel,
    summarize_groups,
)
from myotube.visualization import create_overlay, overlay_png_bytes, render_overlay

REPO_ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


# --------------------------------------------------------------------------- #
# Synthetic label images                                                       #
# --------------------------------------------------------------------------- #
def multi_tube_labels(shape=(600, 800)):
    """Several myotube-like objects of varying width/orientation + non-myotubes."""
    labels = np.zeros(shape, dtype=np.int32)
    labels[50:80, 100:600] = 1                                   # horizontal 30 x 500
    labels[150:170, 100:700] = 2                                 # horizontal 20 x 600
    labels[250:560, 720:760] = 3                                 # vertical 40 x 310
    # diagonal tube swept from disks
    for t in np.linspace(0, 1, 400):
        r, c = 300 + t * 250, 100 + t * 400
        rr, cc = disk((r, c), 12, shape=shape)
        labels[rr, cc] = 4
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    labels[((yy - 450) ** 2 + (xx - 600) ** 2) < 40 ** 2] = 5    # round blob (filtered)
    labels[10:15, 10:20] = 6                                     # debris (filtered)
    labels[220:232, 300:420] = 7                                 # short thin tube
    return labels


def blob_only_labels(shape=(300, 300)):
    labels = np.zeros(shape, dtype=np.int32)
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    labels[((yy - 150) ** 2 + (xx - 150) ** 2) < 60 ** 2] = 1
    labels[10:15, 10:20] = 2
    return labels


CONFIGS = [
    Config(),
    Config(min_object_area=500, min_aspect_ratio=2.0, min_length_um=20.0,
           max_circularity=0.6, min_solidity=0.4, num_diameter_samples=5,
           skeleton_prune_length=10),
]


# --------------------------------------------------------------------------- #
# analyze -- golden equivalence vs frozen legacy                               #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("pixel_size,unit", [(0.65, "um"), (1.0, "pixels")])
def test_analyze_matches_legacy(config, pixel_size, unit):
    masks = multi_tube_labels()
    expected = legacy_process(masks, config, pixel_size, unit, "img_f01.tif", "A1")
    df, filtered, measurements = analyze(masks, config, pixel_size, unit,
                                         "img_f01.tif", "A1")
    assert len(expected) > 0
    assert_frame_equal(df, expected, check_exact=True)
    assert list(df.columns) == MEASUREMENT_COLUMNS
    assert filtered.max() == len(measurements) == len(df)
    assert all("_skeleton_path" in m for m in measurements)


def test_analyze_does_not_mutate_masks():
    masks = multi_tube_labels()
    before = masks.copy()
    analyze(masks, Config(), 0.65, "um", "x.tif", "g")
    np.testing.assert_array_equal(masks, before)


def test_analyze_empty_masks():
    masks = np.zeros((100, 100), dtype=np.int32)
    df, filtered, measurements = analyze(masks, Config(), 0.65, "um", "x.tif", "g")
    assert list(df.columns) == MEASUREMENT_COLUMNS and len(df) == 0
    assert filtered.shape == masks.shape and filtered.max() == 0
    assert measurements == []
    assert_frame_equal(df, legacy_process(masks, Config(), 0.65, "um", "x.tif", "g"))


def test_analyze_fully_filtered():
    masks = blob_only_labels()
    df, filtered, measurements = analyze(masks, Config(), 0.65, "um", "x.tif", "g")
    assert list(df.columns) == MEASUREMENT_COLUMNS and len(df) == 0
    assert filtered.shape == masks.shape and filtered.max() == 0
    assert measurements == []
    assert_frame_equal(df, legacy_process(masks, Config(), 0.65, "um", "x.tif", "g"))


# --------------------------------------------------------------------------- #
# select_channel                                                               #
# --------------------------------------------------------------------------- #
def test_select_channel_legacy_rule():
    two_d = np.arange(20).reshape(4, 5)
    assert select_channel(two_d) is two_d
    last = np.random.default_rng(0).random((10, 12, 3))
    np.testing.assert_array_equal(select_channel(last), last[:, :, 0])
    first = np.random.default_rng(1).random((6, 10, 12))
    np.testing.assert_array_equal(select_channel(first), first[0])
    four_d = np.zeros((2, 3, 4, 5))
    assert select_channel(four_d) is four_d  # legacy: non-3D passes through


def test_select_channel_explicit():
    last = np.random.default_rng(0).random((10, 12, 3))
    np.testing.assert_array_equal(select_channel(last, 2), last[:, :, 2])
    first = np.random.default_rng(1).random((6, 10, 12))
    np.testing.assert_array_equal(select_channel(first, 5), first[5])
    two_d = np.zeros((4, 5))
    assert select_channel(two_d, 0) is two_d


@pytest.mark.parametrize("shape,channel", [
    ((10, 12, 3), 3), ((10, 12, 3), -1), ((6, 10, 12), 6), ((4, 5), 1),
    ((2, 3, 4, 5), 0),
])
def test_select_channel_errors(shape, channel):
    with pytest.raises(ValueError):
        select_channel(np.zeros(shape), channel)


# --------------------------------------------------------------------------- #
# segment with a fake model                                                    #
# --------------------------------------------------------------------------- #
class FakeModel:
    def __init__(self, fail=False, pretrained_model="cpsam"):
        self.fail = fail
        self.pretrained_model = pretrained_model
        self.calls = []

    def eval(self, img, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise IndexError("sporadic MPS failure")
        masks = np.zeros(img.shape, dtype=np.uint16)
        masks[1:3, 1:3] = 1
        return masks, None, None


def test_segment_defaults_and_kwargs():
    model = FakeModel()
    img = np.zeros((8, 8), dtype=np.uint16)
    out = segment(img, model)
    assert out.dtype == np.int32 and out.max() == 1
    assert model.calls == [{"diameter": None, "flow_threshold": 0.4, "cellprob_threshold": 0.0}]
    assert DEFAULT_FLOW_THRESHOLD == 0.4 and DEFAULT_CELLPROB_THRESHOLD == 0.0

    segment(img, model, diameter=0, flow_threshold=0.6, cellprob_threshold=-1.0)
    assert model.calls[-1] == {"diameter": None, "flow_threshold": 0.6, "cellprob_threshold": -1.0}
    segment(img, model, diameter=45.0)
    assert model.calls[-1]["diameter"] == 45.0


def test_segment_cpu_fallback(monkeypatch):
    created = []

    class FakeCellposeModel(FakeModel):
        def __init__(self, gpu=True, pretrained_model=None):
            super().__init__(fail=False, pretrained_model=pretrained_model)
            created.append({"gpu": gpu, "pretrained_model": pretrained_model, "obj": self})

    fake_pkg = types.ModuleType("cellpose")
    fake_models = types.ModuleType("cellpose.models")
    fake_models.CellposeModel = FakeCellposeModel
    fake_pkg.models = fake_models
    monkeypatch.setitem(sys.modules, "cellpose", fake_pkg)
    monkeypatch.setitem(sys.modules, "cellpose.models", fake_models)

    gpu_model = FakeModel(fail=True, pretrained_model="cpsam")
    img = np.zeros((8, 8), dtype=np.uint16)
    out = segment(img, gpu_model, diameter=30.0, flow_threshold=0.5)
    assert len(gpu_model.calls) == 1
    assert len(created) == 1
    assert created[0]["gpu"] is False and created[0]["pretrained_model"] == "cpsam"
    assert created[0]["obj"].calls == [{"diameter": 30.0, "flow_threshold": 0.5,
                                            "cellprob_threshold": 0.0}]
    assert out.dtype == np.int32 and out.max() == 1


# --------------------------------------------------------------------------- #
# pixel size                                                                   #
# --------------------------------------------------------------------------- #
@pytest.fixture
def calibrated_tiff(tmp_path):
    path = tmp_path / "cal.tif"
    img = np.zeros((32, 32), dtype=np.uint16)
    tifffile.imwrite(str(path), img, imagej=True, resolution=(1 / 0.65, 1 / 0.65),
                     metadata={"unit": "um"})
    return path


@pytest.fixture
def plain_tiff(tmp_path):
    path = tmp_path / "plain.tif"
    tifffile.imwrite(str(path), np.zeros((32, 32), dtype=np.uint16))
    return path


def test_resolve_pixel_size_metadata(calibrated_tiff):
    ps, unit = resolve_pixel_size(str(calibrated_tiff), None)
    assert unit == "um" and ps == pytest.approx(0.65, rel=1e-6)
    # user value is only a fallback when not overriding
    ps, unit = resolve_pixel_size(str(calibrated_tiff), 1.3)
    assert ps == pytest.approx(0.65, rel=1e-6)


def test_resolve_pixel_size_override(calibrated_tiff):
    assert resolve_pixel_size(str(calibrated_tiff), 1.3, override=True) == (1.3, "um")
    # override without a value falls back to metadata
    ps, unit = resolve_pixel_size(str(calibrated_tiff), None, override=True)
    assert ps == pytest.approx(0.65, rel=1e-6) and unit == "um"


def test_resolve_pixel_size_uncalibrated(plain_tiff):
    assert resolve_pixel_size(str(plain_tiff), None) == (1.0, "pixels")
    assert resolve_pixel_size(str(plain_tiff), 0.5) == (0.5, "um")


# --------------------------------------------------------------------------- #
# physical-unit helpers                                                        #
# --------------------------------------------------------------------------- #
def test_physical_roundtrip_default():
    d = physical_defaults(0.65)
    assert set(d) == {"min_area_um2", "min_aspect_ratio", "min_length_um",
                      "max_circularity", "min_solidity", "num_diameter_samples",
                      "prune_length_um"}
    assert d["min_area_um2"] == pytest.approx(845.0)
    assert d["prune_length_um"] == pytest.approx(13.0)
    cfg = config_from_physical(0.65, **d)
    ref = Config()
    assert cfg.min_object_area == 2000 == ref.min_object_area
    assert cfg.skeleton_prune_length == 20 == ref.skeleton_prune_length
    for key in ("min_aspect_ratio", "min_length_um", "max_circularity",
                "min_solidity", "num_diameter_samples"):
        assert getattr(cfg, key) == getattr(ref, key)
    assert isinstance(cfg.min_object_area, int)
    assert isinstance(cfg.skeleton_prune_length, int)


@pytest.mark.parametrize("ps", [0.1, 0.325, 0.65, 1.0, 1.3, 2.6])
def test_physical_roundtrip_other_scales(ps):
    cfg = config_from_physical(ps, **physical_defaults(ps))
    assert cfg.min_object_area == 2000
    assert cfg.skeleton_prune_length == 20


def test_config_from_physical_prune_floor():
    cfg = config_from_physical(0.65, **{**physical_defaults(0.65), "prune_length_um": 0.0})
    assert cfg.skeleton_prune_length == 1


def test_config_from_physical_rejects_bad_pixel_size():
    with pytest.raises(ValueError):
        config_from_physical(0, **physical_defaults(0.65))


# --------------------------------------------------------------------------- #
# summarize_groups                                                             #
# --------------------------------------------------------------------------- #
def test_summarize_groups_matches_inline():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({
        "group": ["A1"] * 5 + ["B2"] * 4 + ["C3"] * 1 + ["D4"] * 2,
        "mean_diameter": np.r_[rng.uniform(10, 30, 5), rng.uniform(10, 30, 3), 0.0,
                               17.25, 0.0, 0.0],
    })
    got = summarize_groups(df)
    expected = legacy_summary(df)
    assert_frame_equal(got, expected, check_exact=True)
    assert list(got.columns) == SUMMARY_COLUMNS
    assert "D4" not in got.index            # only zero-diameter rows -> dropped
    assert np.isnan(got.loc["C3", "std"])   # single-row group keeps NaN std


def test_summarize_groups_on_analyze_output():
    masks = multi_tube_labels()
    df1, _, _ = analyze(masks, Config(), 0.65, "um", "a.tif", "A1")
    df2, _, _ = analyze(masks, CONFIGS[1], 0.65, "um", "b.tif", "B1")
    combined = pd.concat([df1, df2], ignore_index=True)
    assert_frame_equal(summarize_groups(combined), legacy_summary(combined))


@pytest.mark.parametrize("df", [
    pd.DataFrame(columns=MEASUREMENT_COLUMNS),
    pd.DataFrame({"group": ["A"], "mean_diameter": [0.0]}),
])
def test_summarize_groups_empty(df):
    out = summarize_groups(df)
    assert len(out) == 0
    assert list(out.columns) == SUMMARY_COLUMNS
    assert out.index.name == "group"


# --------------------------------------------------------------------------- #
# display + overlays                                                           #
# --------------------------------------------------------------------------- #
def test_percentile_stretch():
    img = np.linspace(0, 4095, 10000, dtype=np.float64).reshape(100, 100).astype(np.uint16)
    out = percentile_stretch(img)
    assert out.dtype == np.float64 and out.shape == img.shape
    assert out.min() == 0.0 and out.max() == 1.0
    assert np.all(percentile_stretch(np.full((5, 5), 7)) == 0.0)


def _overlay_inputs():
    masks = multi_tube_labels()
    _, filtered, measurements = analyze(masks, Config(), 0.65, "um", "a.tif", "A1")
    image = percentile_stretch(masks.astype(float))
    return image, filtered, measurements


def test_render_overlay_and_png_bytes():
    image, filtered, measurements = _overlay_inputs()
    fig = render_overlay(image, filtered, measurements, pixel_size=0.65, figsize=(4, 4))
    assert isinstance(fig, Figure)
    data = overlay_png_bytes(fig, dpi=50)
    assert data[:8] == PNG_MAGIC and len(data) > 1000


def test_render_overlay_empty_labels():
    fig = render_overlay(np.zeros((50, 50)), np.zeros((50, 50), np.int32), [],
                         figsize=(2, 2))
    assert overlay_png_bytes(fig, dpi=50)[:8] == PNG_MAGIC


def test_create_overlay_writes_file(tmp_path):
    image, filtered, measurements = _overlay_inputs()
    out = tmp_path / "sub" / "a_measurement_overlay.png"
    create_overlay(image, filtered, measurements, str(out), 0.65)
    assert out.exists() and out.read_bytes()[:8] == PNG_MAGIC


# --------------------------------------------------------------------------- #
# import hygiene                                                               #
# --------------------------------------------------------------------------- #
def test_import_run_inference_without_model():
    code = ("import sys, run_inference; "
            "assert 'cellpose' not in sys.modules, 'cellpose imported at module load'; "
            "assert 'torch' not in sys.modules, 'torch imported at module load'; "
            "import myotube.visualization; "
            "assert 'matplotlib.pyplot' not in sys.modules, 'pyplot imported'; "
            "print('ok')")
    res = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT,
                         capture_output=True, text=True, timeout=120, check=False)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "ok"


@pytest.mark.skipif(not (REPO_ROOT / "workflow" / "scripts" / "aggregate.py").exists(),
                    reason="workflow/ is not shipped in the container image")
def test_aggregate_script_runs_from_any_cwd(tmp_path):
    """aggregate.py is run as a script by Snakemake; it must import myotube itself."""
    masks = multi_tube_labels()
    df1, _, _ = analyze(masks, Config(), 0.65, "um", "a.tif", "A1")
    df2, _, _ = analyze(masks, CONFIGS[1], 0.65, "um", "b.tif", "B1")
    b1, b2, empty = tmp_path / "b1.csv", tmp_path / "b2.csv", tmp_path / "e.csv"
    df1.to_csv(b1, index=False)
    df2.to_csv(b2, index=False)
    pd.DataFrame(columns=MEASUREMENT_COLUMNS).to_csv(empty, index=False)
    out_csv, out_sum = tmp_path / "out" / "m.csv", tmp_path / "out" / "s.csv"
    script = REPO_ROOT / "workflow" / "scripts" / "aggregate.py"
    res = subprocess.run([sys.executable, str(script), str(b1), str(b2), str(empty),
                          "--out-csv", str(out_csv), "--out-summary", str(out_sum)],
                         cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False,
                         env={"PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "4"})
    assert res.returncode == 0, res.stderr
    combined = pd.read_csv(out_csv)
    assert list(combined.columns) == MEASUREMENT_COLUMNS
    assert len(combined) == len(df1) + len(df2)
    expected = legacy_summary(pd.concat([df1, df2], ignore_index=True))
    got = pd.read_csv(out_sum, index_col="group")
    assert_frame_equal(got, expected, check_dtype=False)


@pytest.mark.skipif(not (REPO_ROOT / "workflow" / "scripts" / "aggregate.py").exists(),
                    reason="workflow/ is not shipped in the container image")
def test_aggregate_script_empty_run(tmp_path):
    empty = tmp_path / "e.csv"
    pd.DataFrame(columns=MEASUREMENT_COLUMNS).to_csv(empty, index=False)
    out_csv, out_sum = tmp_path / "m.csv", tmp_path / "s.csv"
    script = REPO_ROOT / "workflow" / "scripts" / "aggregate.py"
    res = subprocess.run([sys.executable, str(script), str(empty),
                          "--out-csv", str(out_csv), "--out-summary", str(out_sum)],
                         cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False)
    assert res.returncode == 0, res.stderr
    assert out_sum.read_text().splitlines()[0] == "group," + ",".join(SUMMARY_COLUMNS)
    assert list(pd.read_csv(out_csv).columns) == MEASUREMENT_COLUMNS


def test_pipeline_module_has_no_heavy_imports():
    src = Path(pipeline.__file__).read_text()
    assert "import torch" not in src
    assert "\nfrom cellpose" not in src and "\nimport cellpose" not in src


# --- OME PhysicalSizeX unit handling (myotube/io.py) ---

def _write_ome(path, size, unit):
    import tifffile
    tifffile.imwrite(str(path), np.zeros((32, 32), np.uint16), ome=True,
                     metadata={"PhysicalSizeX": size, "PhysicalSizeXUnit": unit,
                               "PhysicalSizeY": size, "PhysicalSizeYUnit": unit})


@pytest.mark.parametrize("size,unit,expected", [
    (0.65, "µm", 0.65),
    (650.0, "nm", 0.65),
])
def test_ome_pixel_size_units_converted(tmp_path, size, unit, expected):
    from myotube.io import parse_pixel_size
    p = tmp_path / "ome.tif"
    _write_ome(p, size, unit)
    px, u = parse_pixel_size(str(p), None)
    assert u == "um"
    assert px == pytest.approx(expected)


def test_ome_unknown_unit_not_trusted(tmp_path):
    from myotube.io import parse_pixel_size
    p = tmp_path / "ome.tif"
    _write_ome(p, 1.0, "pixel")
    assert parse_pixel_size(str(p), None) == (1.0, "pixels")


# --- Bounding-box crop in measure_all_myotubes must equal full-frame measurement ---

def test_cropped_measurement_equals_full_frame():
    from skimage.draw import polygon
    from myotube.measurement import measure_all_myotubes, measure_single_myotube

    labels = np.zeros((301, 257), dtype=np.int32)
    # Odd/even offsets, a diagonal tube, and tubes touching each image edge.
    shapes = [
        ([11, 19, 139, 131], [7, 3, 95, 101]),          # diagonal, odd origin
        ([0, 0, 22, 22], [40, 200, 200, 40]),           # touches top edge
        ([279, 279, 301, 301], [30, 180, 180, 30]),     # touches bottom edge
        ([150, 150, 270, 270], [0, 25, 25, 0]),         # touches left edge
        ([60, 60, 200, 200], [232, 257, 257, 232]),     # touches right edge
        ([181, 197, 259, 243], [101, 93, 181, 189]),    # diagonal, other side
    ]
    for i, (rr, cc) in enumerate(shapes, start=1):
        r, c = polygon(rr, cc, labels.shape)
        labels[r, c] = i
    cfg = Config()
    cropped = measure_all_myotubes(labels, cfg, 0.65, "um")
    full = [measure_single_myotube(labels == i, i, cfg, 0.65, "um")
            for i in range(1, labels.max() + 1)]
    assert len(cropped) == len(full) == len(shapes)
    for a, b in zip(cropped, full):
        assert a == b
