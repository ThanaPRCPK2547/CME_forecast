# GCS shape and fit

Open the shape tool with `gcs.bat` from the project folder.

| File | What it does |
|---|---|
| `gcs_model.py` | Builds the 3D shell and projects it into each camera |
| `gcs_automation.py` | Fits the shell to the CME masks and scores the direction relative to Earth |
| `gcs_gui.py` | Window to download images, move the six sliders, and see the wireframe |
| `fit_mask.py` | Reads one `mask.jpg` and writes the six GCS values |

The six values are longitude, latitude, tilt, half-angle, aspect ratio, and height.

From the project folder:

```powershell
python -m gcs.gcs_gui
python -m gcs.fit_mask mask.jpg
```

`fit_mask` accepts a JPEG only. The left half is STEREO and the right half is LASCO. It prints Limb, Full Halo, or nan, and saves `mask_gcs.json` next to the image.

This package uses detections from `../cme/` and files from `../data/` and `../model/`. Each download is stored by the image date under `../output_results/`. After you move the sliders, **Save GCS Parameters** writes a new JSON file beside the image. Clicking again does not overwrite the previous file.
