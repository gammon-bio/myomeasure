"""Fast, GPU-free regression test for the two MyoMeasure correctness invariants.

Run:  python tests/test_invariants.py   (pure stdlib; no cellpose/torch/snakemake needed)

Guards against the subtle failure modes that motivated this workflow:
  * the staged subtree must reproduce derive_group()'s arm label EXACTLY for every well
    shape (direct-child, nested Condition/Well, spaces in path, tiff-only), and
  * the old "mirror rel without the source-root basename" approach must be shown buggy.
Also checks discovery, checksum-verified staging (incl. the .vsi companion sidecar), and
that staging never mutates the source.
"""
import re
import sys
import tempfile
from pathlib import Path

import pytest

_WF_SCRIPTS = Path(__file__).resolve().parents[1] / "workflow" / "scripts"
if not (_WF_SCRIPTS / "myomeasure_lib.py").exists():
    pytest.skip("workflow/ is not shipped in the container image", allow_module_level=True)
sys.path.insert(0, str(_WF_SCRIPTS))
import myomeasure_lib as mm  # noqa: E402


def derive_group(dir_path: Path) -> str:
    """Verbatim copy of run_inference.py:derive_group (so we can test without cellpose)."""
    if dir_path.name == "tiff":
        well = dir_path.parent.name
        condition = dir_path.parent.parent.name
        if condition.startswith("Experiment") or condition in ("test", "data"):
            return well
        return f"{condition}/{well}"
    return dir_path.name


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="mm_invariants_"))
    src = root / "data"                       # source-root basename == "data"
    layouts = {
        "A1": "vsi",                          # direct child of source
        "test/Experiment_2/Control/A1": "vsi",  # nested, condition=Control
        "CAF_C2C12/Well plate_001/A1": "vsi",   # spaces in path
        "B1": "tiff_only",                    # tiff/ but no vsi
    }
    for rel, kind in layouts.items():
        well = src / rel
        if kind == "vsi":
            well.mkdir(parents=True, exist_ok=True)
            (well / "img.vsi").write_bytes(b"fake-vsi")
            comp = mm.vsi_companion(well / "img.vsi") / "stack1"
            comp.mkdir(parents=True, exist_ok=True)
            (comp / "frame_t_0.ets").write_bytes(b"fake-pixels")
        else:
            (well / "tiff").mkdir(parents=True, exist_ok=True)
            (well / "tiff" / "img.tif").write_bytes(b"fake-tif")

    scratch, prefix, failures = root / "scratch", src.name, []

    got = {w["rel"]: w["kind"] for w in mm.discover_wells(src)}
    if got != layouts:
        failures.append(f"discover_wells mismatch: got={got} want={layouts}")

    for rel in layouts:
        g_share = derive_group((src / rel) / "tiff")
        g_staged = derive_group(mm.staged_tiff_dir(scratch, prefix, rel))
        if g_share != g_staged:
            failures.append(f"GROUP DRIFT [{rel}]: share={g_share!r} staged={g_staged!r}")
        else:
            print(f"  ok  {rel:42s} -> group {g_staged!r}")

    if derive_group(scratch / "in" / "A1" / "tiff") == derive_group(src / "A1" / "tiff"):
        failures.append("expected the OLD (prefix-less) mirror to drift for 'A1'")
    else:
        print("  ok  (old prefix-less mirror correctly shown buggy)")

    mm.stage_well(src, "A1", "vsi", scratch, prefix, verify=True)
    if not (mm.staged_well_dir(scratch, prefix, "A1") / "img.vsi").exists():
        failures.append("stage_well did not stage the .vsi")
    if not (mm.staged_well_dir(scratch, prefix, "A1") / "_img_" / "stack1" / "frame_t_0.ets").exists():
        failures.append("stage_well did not stage the .vsi companion sidecar")
    mm.stage_well(src, "B1", "tiff_only", scratch, prefix, verify=True)
    if not (mm.staged_tiff_dir(scratch, prefix, "B1") / "img.tif").exists():
        failures.append("stage_well(tiff_only) did not stage the tiff")
    if not (src / "A1" / "img.vsi").exists():
        failures.append("source file disappeared after staging!")

    for w in mm.discover_wells(src):
        if not re.fullmatch(r"w[0-9a-f]{12}", mm.well_id(w["rel"])):
            failures.append(f"unsafe well_id for {w['rel']}")

    print()
    if failures:
        print("FAIL:")
        for f in failures:
            print("  - " + f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
