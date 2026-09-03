# MyoMeasure pipeline (Snakemake)

Stage-in → convert → infer → stage-out wrapper around the existing **MyoMeasure** scripts
(`convert_vsi_to_tiff.py`, `run_inference.py`) and their existing `cellpose` conda env.

Point it at a source folder on a shared drive. It copies images to **local scratch**
(mirroring the subtree), converts `.vsi` → TIFF, runs Cellpose inference on the local
**Apple-MPS GPU**, and publishes combined results back to a `results/<run_id>/` folder on
the share — verified by checksum, with a `manifest.json` and a `_COMPLETE` commit marker.
Source files on the share are **only ever read** (never moved, deleted, or written to).

## Why a workflow (vs. the old one-shot script)

- **Parallelism where it helps**: staging (IO) and `.vsi`→TIFF conversion (JVM/CPU) run in
  parallel; GPU inference is **serialized** as a Snakemake resource (`gpu=1`) because one
  MPS GPU can't safely run concurrent inference processes.
- **Batched inference**: wells are grouped into batches (default 8) so the slow Cellpose
  model loads once per batch, not once per well.
- **Resume-on-failure**: a dead batch reruns alone; finished batches stay cached. A fresh
  `run_id` reruns only aggregate + publish (inference stays cached).

## Two correctness invariants (verified in the upstream code)

1. **`derive_group()` reads the experimental arm from folder layout** — *only* the two
   directory names directly above `tiff/` (i.e. `<condition>/<well>`). Anything higher — a
   plate, date, or experiment folder — is **not** part of the label. Stage-in mirrors the
   relative subtree *and* preserves the source-root basename, so arms never flatten/pool or
   get relabeled. This two-levels-only rule is why multi-plate sources need care — see
   [Pick the right `source` folder](#pick-the-right-source-folder--one-plate-per-run).
2. **`run_inference.py` writes `*_cp_masks.tif` next to the source TIFF**, not to `-o`.
   Sources live in local scratch, so masks never touch the share. They're published only
   with `keep_masks=true` (otherwise inference runs `--no-save-masks`).

## Requirements

- `snakemake` conda env (Snakemake ≥ 8; tested on 9.22).
- The MyoMeasure `cellpose` conda env (cellpose 4.x, torch + MPS, bioio-bioformats),
  unchanged. Set its location via `scripts_dir` / `conda_env`.

## Run it

Use the launcher — it streams live progress, serializes the GPU, and stamps a safe
`run_id`:

```bash
./run.sh "/Volumes/Lab/Experiments/Exp_42"
```

Dry run (inspect the DAG without doing anything) — extra flags pass through:

```bash
./run.sh "/Volumes/Lab/Experiments/Exp_42" -n
```

Extra `key=value` tokens are appended to `--config`, e.g.
`./run.sh "/Volumes/Lab/Exp_42" wells_per_inference_batch=12 keep_masks=true`.

**Why the launcher (don't call `snakemake` bare for real runs):**
- It runs `conda run --no-capture-output`, so Snakemake's progress **streams live**. A bare
  `conda run -n snakemake …` buffers all output until the end — the terminal looks frozen
  for the whole run even though it's working.
- It stamps `run_id` **in the shell** and passes it via `--config`. Snakemake re-imports the
  Snakefile in worker processes to run `run:` blocks, so a timestamp generated *inside* the
  Snakefile would differ between parses and make `aggregate`/`stage_out` fail
  (`MissingOutputException`). A shell-stamped id is identical everywhere — including across
  cluster nodes. (The Snakefile also self-protects via an env var for bare local runs, but
  the launcher is the robust path.)
- It always uses `--workflow-profile profiles/local`, which sets the `gpu=1` budget that
  serializes inference. A bare `snakemake` without it would run inference jobs in parallel
  on the one MPS GPU (OOM / sporadic MPS errors).

If you ever do call Snakemake directly, mirror those three things:
`conda run --no-capture-output -n snakemake snakemake --workflow-profile profiles/local --config source="…" run_id="$(date +%Y%m%d_%H%M%S)"`.

### Pick the right `source` folder — one plate per run

`derive_group()` labels each well from **only the two folder names directly above its
`tiff/`** — that is, `<condition>/<well>`. Any folder *higher* than those two (a plate, a
date, an experiment name) is **not** part of the label. So if one `source` spans several
plates and two of them reuse the same condition **and** well names, those wells collapse
onto the same group label and get **pooled** in `group_summary.csv`.

Example — a source holding two plates, each with its own `Control`:

```
source/
├── Plate_A/
│   ├── Control/    A1 B1 C1
│   └── Treated/    A2 B2 C2
└── Plate_B/
    ├── Control/    A1 B1 C1      ← same condition + well names as Plate_A
    └── Other/      A3 B3 C3
```

Point `source` at `source/` and both `Plate_A/Control/A1` and `Plate_B/Control/A1` are
labeled with the identical group `Control/A1`, so their myotubes merge into one summary
row. Nothing is lost or overwritten — every image is still staged and measured, and the
internal work key is the full path — but the per-condition stats for any name shared
across plates are blended together, which is almost never what you want. (Conditions with
plate-unique names, like `Treated` vs `Other` above, don't collide.)

**So run one plate at a time.** Point `source` at each plate directory and launch it
separately — each lands in its own `<plate>/results/<run_id>/` with clean, unambiguous
labels:

```bash
./run.sh "…/source/Plate_A"
./run.sh "…/source/Plate_B"
```

Run them **sequentially, not concurrently** — they share the single MPS GPU, so a second
run launched at the same time just competes for it (launched after, it queues and reuses
any cached batches). Only fold multiple plates into one `source` when every condition
folder is uniquely named across all of them.

### Common config (override with `--config key=value`)

| key | default | meaning |
|-----|---------|---------|
| `source` | *(required)* | shared-drive folder to process (read-only) |
| `results_root` | `<source>/results` | where to publish |
| `scripts_dir` | the lab `myotube` path | dir with the MyoMeasure scripts + `myotube/` package |
| `conda_env` | `cellpose` | existing compute env (never modified) |
| `scratch_dir` | `~/.cache/myomeasure` | **local** scratch (rejected if on a share) |
| `run_id` | `<timestamp>_<git-sha>` | results-folder name; set explicitly to resume into the same folder |
| `wells_per_inference_batch` | `8` | wells per `run_inference.py` call |
| `keep_masks` | `false` | sweep `*_cp_masks.tif` into `results/<run_id>/masks/` |
| `verify_checksums` | `true` | sha256-verify every copy |
| `model` / `pixel_size` | `cpsam` / metadata | Cellpose model / pixel-size override |

## Output (`results/<run_id>/`)

- `measurements.csv` — combined per-myotube measurements (keyed by `image` + `group`).
- `group_summary.csv` — per-group diameter stats, recomputed exactly as `run_inference.py`.
- `overlays/<batch>/…` — QC overlays.
- `masks/…` — only if `keep_masks=true` (subtree preserved).
- `manifest.json` — run_id, host, scripts git sha, source root, per-file checksums, config hash.
- `_COMPLETE` — written **last**; consumers must ignore result dirs without it.

## Resume

Outputs are tracked by stable file paths under a run-id-free scratch tree, so just re-run
the same command — finished batches are skipped. To resume an *interrupted* run into the
*same* results folder, pass its id: `--config run_id=20260616_143022_613ca6b`. To rerun a
single batch, delete its sentinel: `rm <scratch>/<slug>/out_batches/b0003/.infer.done`.

## Run on a cluster (no code change)

`profiles/slurm/config.yaml` is a stub: the laptop's `gpu=1` serialization becomes a real
per-job `--gres=gpu:1` request, and batches fan out across nodes. Install the executor
plugin (`pip install snakemake-executor-plugin-slurm`), set account/partition, then:

```bash
conda run -n snakemake snakemake --workflow-profile profiles/slurm \
    --config source=/shared/Exp_42 scratch_dir=/local_scratch/$USER/myomeasure
```

## One-shot (no Snakemake)

`myomeasure_run.py` pushes one folder through end-to-end in a single process (shares all
file ops with the workflow via `workflow/scripts/myomeasure_lib.py`):

```bash
python myomeasure_run.py /Volumes/Lab/Experiments/Exp_42
# --scripts-dir defaults to this repo (where run_inference.py lives); override if needed.
```

## Notes / gotchas

- **Group labels are `<condition>/<well>` from folder layout and pool by design** — see
  [Pick the right `source` folder](#pick-the-right-source-folder--one-plate-per-run) for the
  multi-plate case. `derive_group` also strips `Experiment*`/`test`/`data` roots and merges
  identical bare well names, so a `source` spanning multiple plates or experiments can merge
  distinct wells into one group. `source_root` is recorded in the manifest.
- **TIFF-only wells** (a `tiff/` with no `.vsi`) skip conversion and are inferred directly.
- **Adding/removing source wells** re-chunks batches past the change point (those batches rerun).

## Layout

```
run.sh                          # launcher (USE THIS): live output, safe run_id, gpu=1
Snakefile                       # rules: stage_in / convert / infer / aggregate / stage_out
config.yaml                     # defaults (override via --config)
profiles/local/config.yaml      # gpu=1 serialization, jvm/io throttles
profiles/slurm/config.yaml      # cluster stub
workflow/scripts/
  myomeasure_lib.py             # shared helpers (checksums, staging, stage-out, ...)
  aggregate.py                  # pandas concat + group_summary (runs in cellpose env)
tests/test_invariants.py        # fast, GPU-free correctness check (group labels, staging)
myomeasure_run.py               # one-shot single-process driver
```
