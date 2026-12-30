"""Smoke tests for the Gradio web app, using the stub segmenter (no Cellpose)."""
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("gradio")
os.environ["MYOMEASURE_FAKE_SEG"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

REPO = Path(__file__).resolve().parents[1]
if not (REPO / "app" / "app.py").exists():
    pytest.skip("app/ is not shipped in the container image", allow_module_level=True)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "app"))

import tifffile  # noqa: E402
import app as webapp  # noqa: E402
from myotube.pipeline import MEASUREMENT_COLUMNS  # noqa: E402


def _tubes(dtype, seed):
    rng = np.random.default_rng(seed)
    img = rng.normal(0.05, 0.01, (400, 500))
    for r in (80, 200, 320):
        img[r - 10:r + 10, 40:460] += 0.8
    img = np.clip(img, 0, 1)
    return (img * (65535 if dtype == np.uint16 else 255)).astype(dtype)


def _write(path, arr):
    # 0.65 um/px stored as pixels-per-um in ImageJ metadata
    tifffile.imwrite(path, arr, imagej=True, resolution=(1 / 0.65, 1 / 0.65),
                     metadata={"unit": "um"})
    return str(path)


@pytest.fixture()
def files(tmp_path):
    return [
        _write(tmp_path / "ctrlA_f1.tif", _tubes(np.uint16, 1)),
        _write(tmp_path / "ctrlA_f2.tif", _tubes(np.uint8, 2)),
        _write(tmp_path / "treatB_f1.tif", _tubes(np.uint16, 3)),
    ]


def _vals(**over):
    p = webapp.default_params()
    # tubes are 20 px x 420 px; keep filters permissive-but-default-shaped
    p.update(over)
    return [p[k] for k in webapp.PARAM_KEYS]


def test_single_then_remeasure_no_gpu(files):
    v = _vals()
    before = webapp.GPU_CALLS
    img, df, summ, info, cache = webapp.segment_and_measure(files[0], *v, None)
    assert webapp.GPU_CALLS == before + 1
    assert isinstance(img, np.ndarray) and img.ndim == 3
    assert list(df.columns) == MEASUREMENT_COLUMNS
    assert len(df) >= 1
    assert "0.65" in info and "file metadata" in info
    assert "myotubes measured" in summ

    v2 = _vals(min_length_um=1000.0)  # filter change only
    img2, df2, summ2, _, cache2 = webapp.remeasure(files[0], *v2, cache)
    assert webapp.GPU_CALLS == before + 1  # unchanged
    assert len(df2) == 0 and list(df2.columns) == MEASUREMENT_COLUMNS

    # changing a segmentation parameter invalidates the cache -> error, still no GPU
    import gradio as gr
    with pytest.raises(gr.Error):
        webapp.remeasure(files[0], *_vals(flow_threshold=0.9), cache2)
    assert webapp.GPU_CALLS == before + 1


def test_pixel_size_override(files):
    p = webapp.params_from_values(_vals(pixel_size=0.5, override=True))
    assert webapp.resolve_scale(files[0], p) == (0.5, "user override")
    p = webapp.params_from_values(_vals(pixel_size=0.5, override=False))
    px, src = webapp.resolve_scale(files[0], p)
    assert abs(px - 0.65) < 1e-3 and src == "file metadata"


def test_batch_zip(files, tmp_path):
    bad = tmp_path / "broken.tif"
    bad.write_bytes(b"not a tiff")
    allf = files + [str(bad)]
    v = _vals()
    out = list(webapp.batch_handler(allf, *v, "from filename regex", webapp.DEFAULT_GROUP_REGEX, "g"))
    zip_path, df, summ, status = out[-1]
    assert Path(zip_path).exists()
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        assert {"measurements.csv", "group_summary.csv", "params.json", "README.txt"} <= names
        assert sum(n.startswith("overlays/") and n.endswith("_overlay.png") for n in names) == 3
        meas = pd.read_csv(io.BytesIO(z.read("measurements.csv")))
        assert list(meas.columns) == MEASUREMENT_COLUMNS
        assert set(meas["group"]) == {"ctrlA", "treatB"}
        pj = json.loads(z.read("params.json"))
        for k in ("parameters", "app_version", "git_sha", "cellpose_version", "model",
                  "timestamp_utc", "images", "errors"):
            assert k in pj
        assert pj["model"] == "cpsam"
        assert len(pj["errors"]) == 1 and pj["errors"][0]["image"] == "broken.tif"
        assert "experimental unit" in z.read("README.txt").decode()
    assert "1 error" in status


def test_single_group_mode():
    assert webapp.derive_group_name("x_f3", "single group", "", "W1") == "W1"
    assert webapp.derive_group_name("x_f3", "from filename regex", webapp.DEFAULT_GROUP_REGEX, "") == "x"
    assert webapp.derive_group_name("plain", "from filename regex", webapp.DEFAULT_GROUP_REGEX, "") == "plain"


def test_rejects_non_tiff_and_oversize(tmp_path, monkeypatch):
    import gradio as gr
    p = tmp_path / "a.png"
    p.write_bytes(b"x")
    with pytest.raises(gr.Error):
        webapp.load_channel_image(str(p), None)
    t = _write(tmp_path / "big.tif", _tubes(np.uint8, 0))
    monkeypatch.setattr(webapp, "MAX_PIXELS", 1000)
    with pytest.raises(gr.Error):
        webapp.load_channel_image(t, None)


def test_gpu_duration():
    assert webapp._gpu_duration(np.zeros((1000, 1000))) == 20
    assert webapp._gpu_duration(np.zeros((3000, 3000))) == 40
    assert webapp._gpu_duration(np.zeros((5000, 5000))) == 90


def test_blocks_build_and_no_model_at_import():
    demo = webapp.build_demo()
    assert demo is not None
    assert webapp._MODEL is None
    assert "cellpose" not in sys.modules


def _uncal(tmp_path, name="uncal.tif"):
    p = tmp_path / name
    tifffile.imwrite(p, _tubes(np.uint16, 5))
    return str(p)


def test_uncalibrated_single_errors_then_override_works(tmp_path):
    import gradio as gr
    f = _uncal(tmp_path)
    before = webapp.GPU_CALLS
    with pytest.raises(gr.Error, match="No pixel-size calibration found in uncal.tif"):
        webapp.segment_and_measure(f, *_vals(), None)
    assert webapp.GPU_CALLS == before  # failed before GPU
    assert webapp.default_params()["pixel_size"] is None
    _, df, _, info, _ = webapp.segment_and_measure(f, *_vals(pixel_size=0.65, override=True), None)
    assert "user override" in info and len(df) >= 1


def test_uncalibrated_batch_records_error_and_continues(files, tmp_path):
    f = _uncal(tmp_path)
    out = list(webapp.batch_handler([f, files[0]], *_vals(), "single group", "", "g"))
    zip_path, _, _, status = out[-1]
    with zipfile.ZipFile(zip_path) as z:
        pj = json.loads(z.read("params.json"))
    assert [e["image"] for e in pj["errors"]] == ["uncal.tif"]
    assert "No pixel-size calibration" in pj["errors"][0]["error"]
    assert list(pj["images"]) == ["ctrlA_f1.tif"]


def test_api_parameter_names():
    demo = webapp.build_demo()
    info = demo.get_api_info()["named_endpoints"]
    want = ["diameter", "flow_threshold", "cellprob_threshold", "channel", "pixel_size_um",
            "override_metadata", "min_area_um2", "min_aspect_ratio", "min_length_um",
            "max_circularity", "min_solidity", "diameter_samples", "prune_length_um"]
    names = [x["parameter_name"] for x in info["/batch"]["parameters"]]
    assert names == ["files"] + want + ["group_mode", "group_regex", "single_group"]
    for ep in ("/segment_and_measure", "/remeasure"):
        assert [x["parameter_name"] for x in info[ep]["parameters"]][:14] == ["file"] + want


def test_n_myotubes_counts_only_measured():
    df = pd.DataFrame({"mean_diameter": [10.0, 0.0, 12.0]})
    assert webapp.count_measured(df) == (2, 1)
    assert webapp.count_measured(pd.DataFrame(columns=["mean_diameter"])) == (0, 0)
