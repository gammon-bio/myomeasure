# MyoMeasure web app

A Gradio 6 app (`app/app.py`) that wraps the MyoMeasure pipeline for a Hugging Face Space
on ZeroGPU. TIFF input only in v1.

## Architecture

- `myotube/pipeline.py` holds the shared core (channel selection, Cellpose-SAM `segment`,
  `analyze` = filter + measure, pixel-size resolution, group summaries). The CLI
  (`run_inference.py`), Snakemake workflow and web app all call it.
- **Where the web app and CLI differ:** the CLI applies `min_object_area` (2000 px) and
  `skeleton_prune_length` (20 px) in *pixels* at any resolution. The web app takes these in
  physical units (default 845 um^2 and 13 um) and converts them per image. The two therefore give
  identical results only at 0.65 um/px (the published 10X setup). At other resolutions the web app
  keeps the physical size threshold constant, which is what the manual rescaling in
  `docs/lowres_nd2_settings.md` does for the CLI. To reproduce CLI output at another resolution,
  enter area = 2000 x px^2 and prune = 20 x px in the app.
- `app/app.py` has module-level handlers (callable directly from tests):
  `segment_and_measure` (one GPU call), `remeasure` (CPU only, reuses masks cached in
  `gr.State`, keyed by file + segmentation parameters), and `batch_handler`
  (generator; one GPU call per image, per-image errors recorded, zip output).
- Filters are entered in physical units (um, um^2) and converted to pixels with the pixel
  size used for that image (`config_from_physical`). Pixel size comes from file metadata
  unless overridden. If a file has no calibration and none is entered, the app raises an error
  (single image) or records a per-image error and continues (batch); there is no silent fallback.
- The GPU function is wrapped in `@spaces.GPU(duration=...)`: 20 s up to 4 MP, 40 s up to
  16 MP, 90 s above; images over `MAX_PIXELS` (40 MP) are rejected.
- The same file runs in the repo layout (`app/app.py`, `myotube/` in the parent) and the
  Space layout (`myotube/` next to `app.py`). `scripts/build_space.sh` stages the latter.
- Env: `MYOMEASURE_FAKE_SEG=1` (stub threshold segmenter, no Cellpose import),
  `MYOMEASURE_DEVICE=auto|cpu|mps|cuda`. On HF (`SPACE_ID` set) the model loads at import.

## Who pays

On ZeroGPU each visitor's GPU seconds are billed to their own Hugging Face quota
(as of 2026-09-30: free 5 min/day, PRO 40 min/day, then $1 per 10 GPU-minutes; see
<https://huggingface.co/docs/hub/spaces-zerogpu>). Verify the current numbers there.
Run *Re-measure* instead of *Segment + measure* when only filters change: it uses no GPU.

## Run it on your own hardware

Duplicate the Space (badge on the About tab) or run locally:

```
MYOMEASURE_FAKE_SEG=1 .venv-web/bin/python app/app.py     # UI check with the stub segmenter
.venv-web/bin/python app/app.py                           # real cpsam (loads the model; heavy)
```

Batch from a script (`pip install gradio_client`; keyword arguments, endpoint `/batch`):

```python
from gradio_client import Client, handle_file
client = Client("<user>/<space>")
zip_path, table, summary, status = client.predict(
    files=[handle_file("ctrlA_f1.tif"), handle_file("ctrlA_f2.tif")],
    diameter=0, flow_threshold=0.4, cellprob_threshold=0.0, channel="auto",
    pixel_size_um=0.65, override_metadata=True,   # or None to use file metadata
    group_mode="from filename regex", group_regex=r"^(.*?)_f\d+", single_group="group",
    api_name="/batch",
)
```

Other endpoints: `/segment_and_measure`, `/remeasure`. Filter parameters left unset use
the app defaults. `client.view_api()` lists every parameter name.

## Deploy

Live at <https://huggingface.co/spaces/gammon-bio/myomeasure> (Gradio SDK, ZeroGPU,
Python 3.12 -- ZeroGPU supports 3.10 and 3.12 only, not 3.11).

To redeploy after a change (needs `hf auth login` once, in your own terminal):

```
scripts/build_space.sh --demo path/to/example.tif     # stages dist/space/
hf upload gammon-bio/myomeasure dist/space . --repo-type space --delete "*"
```

TIFFs placed in `examples/` by `--demo` appear as a one-click example on the first tab.
The deployed example is the Figure 1 field (`Con_Veh_Snapshot_20260402_192.tif`).

## Cost guardrails

- Never attach paid (non-ZeroGPU) hardware to the lab Space without a sleep timer and
  a spending limit.
- Queue is capped (`QUEUE_CONCURRENCY`, `QUEUE_MAX_SIZE`), uploads capped
  (`MAX_FILE_SIZE`, `MAX_BATCH_FILES`, `MAX_PIXELS`).

## Limitations

- TIFF only. VSI: run `convert_vsi_to_tiff.py` locally first (VSI support is roadmap).
- The stub segmenter is for tests only and is not a substitute for cpsam.
- Group names are parsed from file names; verify them. The well is the experimental
  unit: aggregate per well before any hypothesis test.
