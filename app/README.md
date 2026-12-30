---
title: MyoMeasure
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.29.0
app_file: app.py
license: mit
python_version: "3.12"
short_description: Myotube diameter measurement (Cellpose-SAM) from TIFF images
---

# MyoMeasure web app

Upload a TIFF of a myotube culture, segment it with Cellpose-SAM (`cpsam`),
filter objects, and measure myotube diameters by skeleton-based perpendicular
ray-casting. Tweak parameters and re-measure without re-running segmentation,
or batch many TIFFs and download a zip (measurements, group summary, overlays,
parameters).

## Use

1. **Try one image** -- drop a `.tif`/`.tiff`, check the detected pixel size, click *Segment + measure*.
   Changing only filter/measurement parameters and clicking *Re-measure* reuses the cached
   segmentation and does not use GPU time.
2. **Batch** -- drop many TIFFs, choose how groups are derived from file names, click *Run batch*.
3. Per-image errors are recorded and do not stop the batch.

## Notes

- TIFF only. Convert VSI files locally with `convert_vsi_to_tiff.py` first.
- GPU time runs on your own Hugging Face ZeroGPU quota. Uploads are temporary and not stored.
- The well is the experimental unit: aggregate per well before any hypothesis test; do not
  test pooled per-myotube values.
- Source and citation: https://github.com/gammon-bio/myomeasure (see `CITATION.cff`).
