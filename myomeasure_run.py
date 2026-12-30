#!/usr/bin/env python3
"""myomeasure_run.py -- single-process stage-in / compute / stage-out for MyoMeasure.

A no-Snakemake convenience driver for quick one-off runs. It now shares ONE implementation
of every file operation with the Snakemake workflow via ``workflow/scripts/myomeasure_lib``,
so the two can't drift. For real runs (parallelism, batching, resume-on-failure) use the
Snakefile; reach for this when you just want to push one folder through end to end.

Point it at a folder on a shared drive (e.g. under /Volumes). It will:
  1. STAGE-IN : copy each well's source images into a local scratch dir, MIRRORING the
                relative subtree AND the source-root basename so derive_group() in
                run_inference.py resolves the same experimental arm as on the share.
  2. CONVERT  : for every .vsi well, run convert_vsi_to_tiff.py (-> well/tiff/).
  3. COMPUTE  : run run_inference.py once over every tiff dir, on the local GPU. Masks
                (hardcoded to img_path.parent) land in scratch, so the share is untouched.
  4. STAGE-OUT: verify (checksum), publish results to <results-root>/<run_id>/ atomically
                with a manifest + a final _COMPLETE marker, then clean up scratch.

Compute runs in the existing `cellpose` conda env via `conda run` (never modified).

Usage:
    python myomeasure_run.py /Volumes/Lab/Experiments/Exp_42
    # --scripts-dir defaults to this repo (where run_inference.py lives); override if needed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "workflow" / "scripts"))
import myomeasure_lib as mm  # noqa: E402

# Default: this repo's root (holds run_inference.py / convert_vsi_to_tiff.py / myotube/).
DEFAULT_SCRIPTS = str(Path(__file__).resolve().parent)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="Folder on the shared drive (read-only)")
    ap.add_argument("--scripts-dir", type=Path, default=Path(DEFAULT_SCRIPTS),
                    help="Dir with run_inference.py / convert_vsi_to_tiff.py")
    ap.add_argument("--results-root", type=Path, default=None,
                    help="Where to publish results (default: <source>/results)")
    ap.add_argument("--scratch-root", type=Path, default=None,
                    help="Parent for local scratch (default: system $TMPDIR)")
    ap.add_argument("--conda-env", default="cellpose",
                    help="Existing conda env holding cellpose/torch/bioio")
    ap.add_argument("--keep-scratch", action="store_true", help="Do not delete scratch")
    ap.add_argument("--keep-masks", action="store_true", help="Bundle masks into results")
    ap.add_argument("--no-verify", dest="verify", action="store_false",
                    help="Skip checksum verification of copies")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    source = args.source.expanduser().resolve()
    scripts = args.scripts_dir.expanduser().resolve()
    results_root = (args.results_root.expanduser().resolve()
                    if args.results_root else source / "results")
    rid = mm.run_id_for(scripts)
    dest = results_root / rid
    prefix = source.name

    scratch = Path(tempfile.mkdtemp(prefix="myomeasure_", dir=args.scratch_root))
    bundle = scratch / "out" / rid

    try:
        mm.assert_local_scratch(scratch, source)

        wells = mm.discover_wells(source)
        if not wells:
            sys.exit(f"No .vsi or tiff/ wells found under {source}")
        print(f"[stage-in] {len(wells)} wells -> {scratch}")
        for w in wells:
            mm.stage_well(source, w["rel"], w["kind"], scratch, prefix, verify=args.verify)

        vsi_wells = [w for w in wells if w["kind"] == "vsi"]
        if vsi_wells:
            print(f"[convert] {len(vsi_wells)} .vsi wells -> TIFF")
            for w in vsi_wells:
                well_dir = mm.staged_well_dir(scratch, prefix, w["rel"])
                subprocess.run(mm.convert_cmd(args.conda_env, scripts, well_dir), check=True)

        tiff_dirs = [mm.staged_tiff_dir(scratch, prefix, w["rel"]) for w in wells]
        bundle.mkdir(parents=True, exist_ok=True)
        print(f"[compute] inference over {len(tiff_dirs)} tiff dirs on the local GPU")
        subprocess.run(
            mm.infer_cmd(args.conda_env, scripts, tiff_dirs, bundle,
                         keep_masks=args.keep_masks, verbose=args.verbose),
            check=True)

        n_masks = mm.collect_masks(scratch, bundle / "masks") if args.keep_masks else 0

        manifest = {
            "run_id": rid,
            "host": socket.gethostname(),
            "scripts_dir": str(scripts),
            "scripts_git_sha": mm.git_sha(scripts),
            "source_root": str(source),
            "results_root": str(results_root),
            "conda_env": args.conda_env,
            "n_wells": len(wells),
            "keep_masks": args.keep_masks,
            "n_masks": n_masks,
            "created": dt.datetime.now().isoformat(),
        }
        print(f"[stage-out] -> {dest}")
        mm.stage_out(bundle, dest, manifest, verify=args.verify)
        print(f"[done] {dest}")

    finally:
        if args.keep_scratch:
            print(f"[scratch kept] {scratch}")
        else:
            import shutil
            shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
