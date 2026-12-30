# Changelog

## 1.1.0 (2026-12-29) -- web app, shared core, Snakemake workflow

### Added
- **Web app** (`app/`): Gradio 6 app for a Hugging Face Space on ZeroGPU. Single-image
  segment + measure with adjustable parameters, CPU-only re-measure from cached masks,
  batch processing to a zip (`measurements.csv`, `group_summary.csv`, overlays,
  `params.json`, `README.txt`). TIFF input only. Named `gradio_client` API
  (`/segment_and_measure`, `/remeasure`, `/batch`). See `docs/web_app.md`.
- `myotube/pipeline.py`: shared array-in/result-out core (`select_channel`, `segment`,
  `analyze`, `resolve_pixel_size`, `summarize_groups`, physical-unit config helpers).
- `run_inference.py`: `--diameter`, `--flow-threshold`, `--cellprob-threshold` flags
  (defaults unchanged: auto / 0.4 / 0.0).
- `scripts/build_space.sh`: stages `dist/space/` for pushing to a Space.
- Tests: `tests/test_pipeline_core.py` (golden equivalence against a frozen copy of the
  pre-refactor logic), `tests/test_app_smoke.py` (stub segmenter, no Cellpose).

- Web app: optional one-click example image (`examples/*.tif` staged by
  `scripts/build_space.sh --demo`); Space pinned to Python 3.12 (ZeroGPU does not offer 3.11).
- Merged `main`'s OME-TIFF calibration unit fix into `web-app` (2026-12-29).
- README: live Space link, Snakemake workflow section, updated structure, dependencies,
  versions and tests.
- `tests/test_invariants.py`, `tests/test_app_smoke.py` skip when `workflow/` or `app/` is
  absent, so the container build gate (which ships neither) still passes.

### Changed
- `myotube/measurement.py`: `measure_all_myotubes` measures each myotube inside its
  bounding box (2 px background margin, even-aligned origin) instead of the full frame.
  ~85x faster (53-63 s -> 0.6-0.7 s per 2304x2304 image, 235-278 myotubes). Output is
  identical: every field incl. overlay coordinates matched the previous code on two real
  Experiment_1/A3 images, and `measurements.csv` was byte-identical; edge-touching and
  odd-offset objects are covered by `test_cropped_measurement_equals_full_frame`.
- `run_inference.py`, `measure_from_masks.py`, `workflow/scripts/aggregate.py` call the
  shared core; CSV schema and group-summary logic now defined once. Default CLI output is
  unchanged (golden test; overlay PNG pixel-identical).
- `myotube/visualization.py`: overlay rendering uses the matplotlib OO API (thread-safe);
  `create_overlay` signature and output unchanged.

### Fixed
- `myotube/io.py`: OME `PhysicalSizeX` now honours `PhysicalSizeXUnit` (e.g. nm -> um);
  unsupported units are ignored instead of silently read as um. Affects only OME-TIFFs
  whose unit is not um.
- README: `--pixel-size` is a fallback when the TIFF has no calibration; embedded metadata
  takes precedence (this was always the behaviour; the docs said otherwise).
