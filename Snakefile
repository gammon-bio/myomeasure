# Snakefile — MyoMeasure stage-in / convert / infer / stage-out
#
# Wraps the EXISTING MyoMeasure scripts (convert_vsi_to_tiff.py, run_inference.py) and
# their EXISTING conda env (`cellpose`). Snakemake adds: parallel CPU/IO steps, batched
# GPU inference serialized via a `gpu` resource, resume-on-failure at batch granularity,
# and full config parameterization (laptop or cluster, no code change).
#
# Run it (from the `snakemake` env) via a profile so the GPU stays serialized:
#   conda run -n snakemake snakemake --workflow-profile profiles/local \
#       --config source="/Volumes/Lab/Experiments/Exp_42"
#
# The compute steps shell out to `cellpose` via `conda run`; the `cellpose` env is never
# modified. All file ops use list-arg subprocess (never `shell:`), so spaces/parens in
# real paths pass through unquoted.

import datetime as dt
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

# --- locate the shared lib (pure stdlib; safe to import in the snakemake env) ---
_SCRIPTS_DIR = Path(workflow.basedir) / "workflow" / "scripts"
sys.path.insert(0, str(_SCRIPTS_DIR))
import myomeasure_lib as mm  # noqa: E402

AGGREGATE_PY = str(_SCRIPTS_DIR / "aggregate.py")


configfile: "workflow_config.yaml"


def _cfg(key, default=None):
    val = config.get(key, default)
    return default if val is None else val


# --- resolve config (every key is CLI-overridable: --config key=value) ---
if not config.get("source"):
    sys.exit("ERROR: set 'source' (the shared-drive folder), e.g. "
             "--config source=/Volumes/Lab/Experiments/Exp_42")

SOURCE   = Path(_cfg("source")).expanduser().resolve()
SCRIPTS  = Path(_cfg("scripts_dir", str(workflow.basedir))).expanduser().resolve()
CONDA    = _cfg("conda_env", "cellpose")
SCRATCH  = Path(_cfg("scratch_dir", "~/.cache/myomeasure")).expanduser().resolve()
RESULTS  = Path(_cfg("results_root", str(SOURCE / "results"))).expanduser().resolve()
BATCH_N  = int(_cfg("wells_per_inference_batch", 8))
KEEP_MASKS = bool(_cfg("keep_masks", False))
VERIFY     = bool(_cfg("verify_checksums", True))
MODEL    = _cfg("model", "cpsam")
PIXEL    = config.get("pixel_size", None)
VERBOSE  = bool(_cfg("verbose", False))

# run_id MUST be stable across Snakemake's worker re-parse of this Snakefile: `run:`
# blocks re-import the module, so a bare datetime.now() default would generate a NEW
# timestamp in the worker, the declared output path (scheduler parse) and the path the
# job actually writes (worker parse) would diverge, and aggregate/stage_out fail with
# MissingOutputException. So: an explicit run_id always wins; otherwise generate once and
# propagate via the environment (inherited by local worker subprocesses). A genuinely new
# invocation starts with a clean env and gets a fresh timestamp -> still one folder per run.
# NOTE: env vars do NOT cross to remote cluster nodes; on a cluster, pass run_id explicitly
# (run.sh does this for you).
if config.get("run_id"):
    RUN_ID = str(config["run_id"])
elif os.environ.get("MYOMEASURE_RUN_ID"):
    RUN_ID = os.environ["MYOMEASURE_RUN_ID"]
else:
    RUN_ID = mm.run_id_for(SCRIPTS)
    os.environ["MYOMEASURE_RUN_ID"] = RUN_ID

PREFIX      = SOURCE.name                 # group-label anchor (see myomeasure_lib)
SLUG        = mm.source_slug(SOURCE)
SCRATCH_SRC = SCRATCH / SLUG              # per-source scratch, run-id-free (so it caches)

# --- safety: scratch must be local; source is treated read-only throughout ---
SCRATCH_SRC.mkdir(parents=True, exist_ok=True)
mm.assert_local_scratch(SCRATCH_SRC, SOURCE)

# --- discovery (read-only walk, cached to wells.tsv to avoid re-walking on resume) ---
WELLS = mm.load_or_discover_wells(
    SOURCE, SCRATCH_SRC / "wells.tsv", rediscover=bool(_cfg("rediscover", False)))
if not WELLS:
    sys.exit(f"ERROR: no .vsi or tiff/ wells found under {SOURCE}")

REL_OF_WID  = {mm.well_id(w["rel"]): w["rel"] for w in WELLS}
KIND_OF_WID = {mm.well_id(w["rel"]): w["kind"] for w in WELLS}
WIDS = [mm.well_id(w["rel"]) for w in WELLS]   # sorted (WELLS is sorted by rel)

# Warn on the known derive_group landmine: a well dir literally named "tiff".
for w in WELLS:
    if Path(w["rel"]).name == "tiff":
        print(f"WARNING: well {w['rel']!r} is named 'tiff' — derive_group() may misread "
              "its group.", file=sys.stderr)

# --- deterministic batches of well-ids (chunk the sorted list) ---
BATCHES = {f"b{idx:04d}": WIDS[i:i + BATCH_N]
           for idx, i in enumerate(range(0, len(WIDS), BATCH_N))}

print(f"[myomeasure] source={SOURCE}", file=sys.stderr)
print(f"[myomeasure] {len(WELLS)} wells -> {len(BATCHES)} batches of <= {BATCH_N} "
      f"| run_id={RUN_ID} | scratch={SCRATCH_SRC}", file=sys.stderr)


# --- path helpers (tracked sentinels use clean ids; real files mirror the subtree) ---
def staged_sentinel(wid):    return SCRATCH_SRC / ".sentinels" / "staged"    / f"{wid}.done"
def converted_sentinel(wid): return SCRATCH_SRC / ".sentinels" / "converted" / f"{wid}.done"
def tiff_dir_of(wid):        return mm.staged_tiff_dir(SCRATCH_SRC, PREFIX, REL_OF_WID[wid])
def batch_out(b):            return SCRATCH_SRC / "out_batches" / b
def run_out():               return SCRATCH_SRC / "out" / RUN_ID


wildcard_constraints:
    wid=r"w[0-9a-f]{12}",
    batch=r"b[0-9]+",


def batch_infer_inputs(wildcards):
    """A batch depends on each member's convert sentinel (vsi) or stage sentinel
    (tiff_only — nothing to convert)."""
    deps = []
    for wid in BATCHES[wildcards.batch]:
        if KIND_OF_WID[wid] == "vsi":
            deps.append(str(converted_sentinel(wid)))
        else:
            deps.append(str(staged_sentinel(wid)))
    return deps


localrules: all, aggregate, stage_out


rule all:
    input:
        RESULTS / RUN_ID / "_COMPLETE"


# 1. STAGE-IN — copy a well's source images share -> local scratch, mirroring the
#    subtree, checksum-verified. Never writes to the share.
rule stage_in:
    output:
        touch(str(SCRATCH_SRC / ".sentinels" / "staged" / "{wid}.done"))
    resources:
        io=1
    run:
        wid = wildcards.wid
        mm.stage_well(SOURCE, REL_OF_WID[wid], KIND_OF_WID[wid],
                      SCRATCH_SRC, PREFIX, verify=VERIFY)


# 2. CONVERT — .vsi -> tiff/ (only for vsi wells). JVM-heavy, so throttled via `jvm`.
rule convert:
    input:
        str(SCRATCH_SRC / ".sentinels" / "staged" / "{wid}.done")
    output:
        touch(str(SCRATCH_SRC / ".sentinels" / "converted" / "{wid}.done"))
    resources:
        jvm=1
    run:
        well_dir = mm.staged_well_dir(SCRATCH_SRC, PREFIX, REL_OF_WID[wildcards.wid])
        subprocess.run(mm.convert_cmd(CONDA, SCRIPTS, well_dir), check=True)


# 3. INFER — one run_inference.py call per batch (one model load amortized over the
#    batch). `gpu=1` serializes inference on the single MPS GPU; masks land in each
#    well's scratch tiff/ (never the share). NO run_id here -> per-batch results cache.
rule infer:
    input:
        batch_infer_inputs
    output:
        csv=str(SCRATCH_SRC / "out_batches" / "{batch}" / "measurements.csv"),
        done=touch(str(SCRATCH_SRC / "out_batches" / "{batch}" / ".infer.done"))
    resources:
        gpu=1
    run:
        b = wildcards.batch
        tiff_dirs = [tiff_dir_of(wid) for wid in BATCHES[b]]
        subprocess.run(
            mm.infer_cmd(CONDA, SCRIPTS, tiff_dirs, batch_out(b),
                         model=MODEL, pixel_size=PIXEL,
                         keep_masks=KEEP_MASKS, verbose=VERBOSE),
            check=True)


# 4. AGGREGATE — concat all batch CSVs and recompute group_summary (pandas, in cellpose).
#    Depends on run_id, so a fresh run reruns only this + stage_out (infer stays cached).
rule aggregate:
    input:
        expand(str(SCRATCH_SRC / "out_batches" / "{batch}" / "measurements.csv"),
               batch=sorted(BATCHES))
    output:
        csv=str(SCRATCH_SRC / "out" / RUN_ID / "measurements.csv"),
        summary=str(SCRATCH_SRC / "out" / RUN_ID / "group_summary.csv")
    run:
        cmd = mm.conda_python(CONDA) + [AGGREGATE_PY, *list(input),
                                        "--out-csv", output.csv,
                                        "--out-summary", output.summary]
        subprocess.run(cmd, check=True)


# 5. STAGE-OUT — assemble the bundle (CSVs + overlays [+ masks]) and publish atomically
#    to results/<run_id>/ with checksums, manifest.json, and a final _COMPLETE marker.
rule stage_out:
    input:
        csv=str(SCRATCH_SRC / "out" / RUN_ID / "measurements.csv"),
        summary=str(SCRATCH_SRC / "out" / RUN_ID / "group_summary.csv"),
        batches=expand(str(SCRATCH_SRC / "out_batches" / "{batch}" / ".infer.done"),
                       batch=sorted(BATCHES))
    output:
        str(RESULTS / RUN_ID / "_COMPLETE")
    run:
        bundle = run_out()
        # QC overlays: keep per-batch namespacing (run_inference flattens same-named
        # images within a -o dir; namespacing by batch avoids cross-batch loss).
        for b in sorted(BATCHES):
            pngs = sorted(batch_out(b).glob("*_measurement_overlay.png"))
            if not pngs:
                continue
            odir = bundle / "overlays" / b
            odir.mkdir(parents=True, exist_ok=True)
            for f in pngs:
                shutil.copy2(f, odir / f.name)

        n_masks = mm.collect_masks(SCRATCH_SRC, bundle / "masks") if KEEP_MASKS else 0

        manifest = {
            "run_id": RUN_ID,
            "host": socket.gethostname(),
            "scripts_dir": str(SCRIPTS),
            "scripts_git_sha": mm.git_sha(SCRIPTS),
            "source_root": str(SOURCE),
            "results_root": str(RESULTS),
            "conda_env": CONDA,
            "model": MODEL,
            "pixel_size": PIXEL,
            "n_wells": len(WELLS),
            "n_batches": len(BATCHES),
            "wells_per_inference_batch": BATCH_N,
            "keep_masks": KEEP_MASKS,
            "n_masks": n_masks,
            "verify_checksums": VERIFY,
            "created": dt.datetime.now().isoformat(),
        }
        cfg_path = Path(workflow.basedir) / "config.yaml"
        if cfg_path.exists():
            manifest["config_sha256"] = mm.sha256(cfg_path)

        mm.stage_out(bundle, RESULTS / RUN_ID, manifest, verify=VERIFY)
        print(f"[stage-out] published -> {RESULTS / RUN_ID}", file=sys.stderr)
