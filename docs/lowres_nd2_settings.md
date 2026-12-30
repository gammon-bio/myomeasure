# Low-resolution (collaborator ND2) pipeline settings

Authoritative record of the parameter changes required to run the collaborator's
low-resolution images through the MyoMeasure pipeline. This supersedes the brief
`SETTINGS` note in `pipeline_test_output/README.txt` (which listed only one of the
two pixel-denominated knobs).

- Source images: `new_data/S1_w1_48h_f1002.nd2`, `S1_w3_48h_f1001.nd2`
- Imaged on a different microscope (Nikon `.nd2`, 2-channel: `10x GFP` + `10x dapi`), 536x536.
- **Native calibration: 2.211308749432857 um/px** (from ND2 metadata), vs our in-house
  Olympus `0.65 um/px` -- i.e. ~3.4x coarser sampling.
- Verified against source repo `~/Desktop/.../myotube` on 2026-08-19 (read-only).

---

## The core fact: only resolution-dependent knobs change

`run_inference.py` (the script the Snakemake pipeline actually calls) runs cpsam with
**no classical preprocessing, no fragment merging** (see its own docstring). It reads a
`config.yaml` sitting next to it and applies **only these 7 keys**:

    min_object_area, min_aspect_ratio, min_length_um,
    max_circularity, min_solidity, num_diameter_samples, skeleton_prune_length

Of those 7, **two are measured in PIXELS** and therefore must be rescaled for the coarser
sampling. The other five are in microns or dimensionless and are **resolution-robust --
leave them at stock.**

| Parameter              | Unit        | Stock (0.65 um/px) | Low-res (2.211 um/px) | Why |
|------------------------|-------------|--------------------|-----------------------|-----|
| `min_object_area`      | **pixels**  | 2000               | **173**               | Preserve the same physical area floor: 2000 x 0.65^2 = 845 um^2; 845 / 2.211^2 = 173 px. Equivalent: 2000 x (0.65/2.211)^2. Stock 2000 px at 2.211 um/px = a 9,780 um^2 floor and deletes nearly everything. |
| `skeleton_prune_length`| **pixels**  | 20                 | **6**                 | Preserve the ~13 um branch-prune floor: 20 x 0.65 = 13 um; 13 / 2.211 = 6 px. Stock 20 px at 2.211 um/px = 44 um, which over-prunes real short branches and can drop short myotubes' skeletons. |
| `min_aspect_ratio`     | ratio       | 3.0                | 3.0 (unchanged)       | dimensionless |
| `min_length_um`        | **um**      | 50.0               | 50.0 (unchanged)      | already physical |
| `max_circularity`      | ratio       | 0.5                | 0.5 (unchanged)       | dimensionless |
| `min_solidity`         | ratio       | 0.3                | 0.3 (unchanged)       | dimensionless |
| `num_diameter_samples` | count       | 9                  | 9 (unchanged)         | dimensionless |

Cellpose segmentation params are identical to stock and are NOT read from config.yaml by
run_inference (hardcoded / CLI): `model=cpsam, diameter=None, flow_threshold=0.4,
cellprob_threshold=0.0`.

### CAVEAT on the 2026-08-13 QC test
The exploratory test in `pipeline_test_output/` rescaled **only `min_object_area` (->173)**
and left `skeleton_prune_length` at the stock **20 px (= 44 um effective)**. A production
low-res run should also set `skeleton_prune_length: 6`. The impact of that second change on
the test's 49 measured myotubes has NOT been re-quantified -- treat the test's diameters as
indicative, not final.

---

## Pixel calibration (must be correct or all um values are wrong)

Two equivalent ways to get 2.211 um/px into the measurement:

1. **Embed it in the TIFF** during ND2 -> TIFF conversion (what the test did), then leave
   `pixel_size: null` so it's read from metadata. Preferred -- travels with the file.
2. **Override at run time:** `--pixel-size 2.211308749432857` on run_inference, or set
   top-level `pixel_size: 2.211308749432857` in `measurements/config.yaml`.

---

## Operational mechanism (how to actually run these)

Three things are NOT wired into the stock pipeline and must be handled:

1. **ND2 ingestion + channel selection.** The stock `convert_vsi_to_tiff.py` globs only
   `*.vsi` and does no channel selection. ND2s are 2-channel; **segment GFP only (channel 0;
   `10x GFP`), drop DAPI.** Read via `bioio_bioformats` (Bio-Formats reads ND2; already in
   the `cellpose` env). Write a calibrated single-channel ImageJ TIFF with 2.211 um/px in the
   resolution tags. A standalone converter that does this is in the session scratch
   (`scratchpad/nd2_test/convert_nd2.py`); it is not part of the repo.

2. **min_object_area / skeleton_prune_length overrides.** `run_inference.py` has NO
   `--min-area` flag (the `--min-area` in `myotube/config.py` belongs to a different, unused
   entry point). The ONLY way in is the `config.yaml` next to run_inference, which lives in
   the source repo. Per the standing rule, do NOT edit the source repo: **clone it, edit the
   clone's `config.yaml`** (`min_object_area: 173`, `skeleton_prune_length: 6`), then point
   `scripts_dir` in `measurements/config.yaml` at the clone.

3. Everything else (Snakemake orchestration, stage-in/out) is unchanged.

### Drop-in config.yaml diff for the cloned repo
```yaml
# in <clone>/config.yaml
min_object_area: 173          # was 2000  (preserve 845 um^2 floor at 2.211 um/px)
skeleton_prune_length: 6      # was 20    (preserve ~13 um branch-prune floor)
# all other keys: leave at stock
```

---

## Bottom line

Not an overhaul -- the measurement math (skeleton + distance-transform + perpendicular rays,
then x pixel_size) is resolution-independent once calibration is right. The required changes
are: one calibrated ND2->TIFF conversion step (GFP channel), and two pixel-denominated filter
values in a cloned config.yaml. The open question is not compatibility but data quality
(uneven staining / confluence / boundary blur at low res) -- see `pipeline_test_output/`.
