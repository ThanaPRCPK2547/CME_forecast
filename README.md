# CME and GCS guide

This project downloads SOHO LASCO C2 and STEREO-A COR2 images, finds a coronal mass ejection (CME), and fits a 3D Graduated Cylindrical Shell (GCS).

To pick a time, download images, and see the result, double-click [launch_date_range_gui.cmd](launch_date_range_gui.cmd).

## First-time setup

1. Install 64-bit Python 3.10, 3.11, or 3.12 from [python.org](https://www.python.org/downloads/windows/). Tick **Add Python to PATH**.
2. Connect to the internet and double-click [setup_env.bat](setup_env.bat).
3. Wait until the window says **Setup finished**, then close it.

The script creates `.venv` and installs the libraries. You do not install them one by one. Later runs do not need setup again.

## Which file to open

| You want to | Double-click |
|---|---|
| Choose a time, download images, and see the CME and GCS result | [launch_date_range_gui.cmd](launch_date_range_gui.cmd) |
| Do the same, and also start the background collector | [gui.bat](gui.bat) |
| Adjust the GCS shape by hand | [gcs.bat](gcs.bat) |
| Watch events and the 3D CME wave in the Tracker | [tracker.bat](tracker.bat) |

`gui.bat` and `tracker.bat` start the background collector together. Closing the window does not stop that collector. Use `launch_date_range_gui.cmd` when you only want to look at past images.

## Download images and read the result

Times in the window are **UTC**. Thailand time minus 7 hours is UTC. Example: 21:00 in Thailand is 14:00 UTC. Use the year in CE (2024, not a Buddhist-era year).

1. Open **launch_date_range_gui.cmd**.
2. Set **Start (UTC)** and **End (UTC)**.
3. Set **Interval**. `12 minutes` asks for one image every 12 minutes.
4. Leave **Max Frames** at `1000` unless you need a hard cap.
5. Click **Download Images**. The pictures appear when each one is saved. Nothing is analysed yet.
6. Click **Run Automated Audit**.
7. Read the table:
   - **CME FOUND** means a CME is in that frame.
   - **nan** means that frame has no CME. This is not an error.
   - **FAILED** means that frame could not be processed.
8. Click **Save Results (CSV)**. A message shows the full path of the new file. Clicking again writes a new file and does not overwrite the old one.

Each image panel shows its own date and time. The left panel is STEREO-A COR2. The right panel is SOHO LASCO C2. The two times can differ by a few minutes. If STEREO has no image for that time, the left panel says **no image**.

The number of saved images depends on what the Helioviewer API has. If you hit Max Frames, raise the cap or widen the interval. If a frame is skipped, the status line says why.

## Where to connect an image API

The windows do not contain the web address. Each window calls one Python file. Put the real API in that file. There is no backup API yet. Add it in the same function, and call it only when the real API has no image for that time.

| Window | File to edit | Function | What to change |
|---|---|---|---|
| `gui.bat` and `launch_date_range_gui.cmd` | [cme/temporal_input.py](cme/temporal_input.py) | `fetch_operational_pair` | The real address is `API` near the top of the file. It is `https://api.helioviewer.org/v2/`. LASCO C2 is source id `4`. STEREO-A COR2 is source id `29`. Add the backup call in `fetch_operational_pair` when that function is about to skip the frame. |
| `gcs.bat` | [gcs/gcs_gui.py](gcs/gcs_gui.py) | `fetch_helioviewer_datetime` | The real addresses are written out in full in that function (`getClosestImage` and `takeScreenshot` on `api.helioviewer.org`). Add the backup call in the same function when those requests fail or return no image. |

The background collector (`cme/cme_background_service.py`) uses the same `fetch_operational_pair` as the main window. Changing `cme/temporal_input.py` covers both. Do not put the API address in `cme/main_cme_gui.py`.

Two other scripts still call Helioviewer on their own. They are not used by the GUI: `cme/realtime_cme_monitor.py` and `trainmodel/daily_cme_retrainer.py`.

## GCS page

1. Open **gcs.bat**.
2. Click **Select by Date and Time...** and open the **Helioviewer Online** tab.
3. Choose **Single Image Pair** for one time, or **Time-Series Sequence** for a range.
4. Enter the UTC time and click **Fetch Image(s) from Helioviewer**.
5. Look at the images. Move the six GCS sliders. Use **Prev / Next** to step through a sequence.
6. Click **Save GCS Parameters**. The six values are saved as a new JSON file next to the image. Clicking again does not overwrite the previous file.

## Fit a mask file

If you already have a mask and only want the six GCS numbers, run this from the project folder:

```powershell
.\.venv\Scripts\python.exe -m gcs.fit_mask mask.jpg
```

The file must be a JPEG. The left half is the STEREO mask and the right half is the LASCO mask. Pixel values are `0` background, `1` CME in LASCO, and `2` CME in STEREO. A black-and-white JPEG is also accepted: bright pixels on the left are STEREO and bright pixels on the right are LASCO.

The fit decides the type:

- **Limb** is a CME off to the side.
- **Full Halo** is a CME aimed toward the observer.
- **nan** means the LASCO mask has no CME large enough to fit (under 2000 pixels).

The six values are `lon`, `lat`, `tilt`, `half_angle`, `aspect_ratio`, and `height`. They are printed in the window and saved next to the image as `mask_gcs.json`.

## Where files go

Downloaded images are grouped by the **image date in UTC**, not by the day you clicked Download. One click that crosses midnight makes one folder per image date. The folder name inside the date is the clock time of the click, so you can see which click they came from.

```text
output_results/
  2024-05-10/
    gcs_range_14-30-25_123456/
      combined_20240510_233000_d4c2A_temporal.png
      combined_20240510_233000_d4c2A_temporal.json
      request.json
      cme_results_2024-05-10_14-40-00.csv
  2024-05-11/
    gcs_range_14-30-25_123456/
      combined_20240511_000000_d4c2A_temporal.png
```

| Folder | What is in it |
|---|---|
| [output_results/](output_results/) | Downloaded images, the JSON next to each image, and CSV results |
| [model/](model/) | The five model files used by the program, plus new training runs |
| [trainmodel/](trainmodel/) | Training scripts, one per model |
| [cme/](cme/README.md) | Detection, tracking, and the main window |
| [gcs/](gcs/README.md) | The 3D shape and the GCS fit |
| [data/](data/) | Training sets, image cache, and the CME catalog |
| [notebooks/cme_pipeline.ipynb](notebooks/cme_pipeline.ipynb) | The same steps, one cell at a time, on two sample events |

The Tracker catalog is `data/cme_events_catalog.json`. The background collector writes it. Images you download in the GUI do not go into that catalog. The Tracker page reads the catalog about every 30 seconds at `http://127.0.0.1:8766/`.

## If something fails

| What you see | What to do |
|---|---|
| The first launch fails | Check the Python version, then run `setup_env.bat` again |
| Setup fails | Check the internet connection and keep the error text from the black window |
| Download finishes with no images | Check that the times are UTC. Try an older range. Helioviewer is often many hours behind real time, and a frame is skipped when it has no usable earlier image |
| Every row says FAILED | Close the window and open it again so it loads the current code |
| Tracker does not open | Install Edge or Chrome, and make sure nothing else is using port 8766 |
| A model file is missing | Confirm these five files are in `model/`: `cme_unet_best.pth`, `cme_unet_halo_v2.pth`, `cme_unet_stereo_panel.pth`, `cme_unet_limb_longgap.pth`, `cme_unet_stereo_beacon.pth` |
| A notebook cell fails on another computer | Unzip the whole archive so `cme`, `model`, and `notebooks` stay side by side. Open `notebooks/cme_pipeline.ipynb` from that folder, then restart the kernel and run all cells. Do not copy out only the `.ipynb` file |

To stop the background collector, open **Task Manager**, go to **Details**, show the **Command line** column, and end only the `python.exe` process whose command line contains `cme_background_service.py`.

## Training data

The five models were trained from `data/temporal_v1/`. Each folder has `train`, `valid`, and `test`. Every image has a matching `_mask.png`.

| Model in `model/` | Role | Training script | Training images in `data/temporal_v1/` | Validation set |
|---|---|---|---|---|
| `cme_unet_best.pth` | Limb expert | `trainmodel/train_limb.py` | `limb` (126) plus `limb_human_v3_train` (110) | `limb/valid` |
| `cme_unet_halo_v2.pth` | Halo expert | `trainmodel/train_halo.py` | `halo` (105), mixed half and half with `limb` | `halo/valid` |
| `cme_unet_stereo_panel.pth` | STEREO panel | `trainmodel/train_stereo_panel.py` | `limb_stereo_aug` (220) | `limb_stereo_aug/valid` |
| `cme_unet_limb_longgap.pth` | Slow CME, 60-minute gap | `trainmodel/train_limb_longgap.py` | `gap60_mix` (230) | `gap60_limb/valid` |
| `cme_unet_stereo_beacon.pth` | STEREO beacon images | `trainmodel/train_stereo_beacon.py` | `limb_stereo_beacon` (92) | `limb_stereo_beacon/valid` |

| Folder | train / valid / test | Built from |
|---|---|---|
| `limb` | 126 / 26 / 34 | Roboflow limb labels in `data/train`, `data/valid`, `data/test` |
| `halo` | 105 / 21 / 33 | Halo labels in `data/halo_rf_v1` |
| `limb_human_v3_train` | 110 / - / - | Five extra hand-drawn sets (`limb1` to `limb5`) |
| `limb_stereo_aug` | 220 / 26 / 34 | 126 limb images plus 94 halo images, STEREO side only |
| `gap60_mix` | 230 / - / - | 175 images at a 60-minute gap plus 55 hand-drawn slow CMEs (`slow_human_v1`) |
| `gap60_limb` | 122 / 24 / 33 | Limb images paired with a frame 60 minutes earlier |
| `limb_stereo_beacon` | 92 / 18 / 18 | 38 limb images plus 54 halo images, STEREO side replaced by beacon images |

How each set was built is recorded in `data/temporal_v1/manifest.json` and `gap60_build.json`. The original Roboflow exports are in `data/source_archives/`.

Do not train on `data/temporal_v1/_quarantine_heldout_leak/`. Those frames also appear in the test set. `limb_human_v1_heldout` and `data/system_test` are for measuring only.

`CME_train_data.zip` contains the training folders above. Unzip it in the project folder.

## Move to another computer, or train

Pack a copy from PowerShell in the project folder:

```powershell
.\scripts\maintenance\pack_portable.ps1 -Dest G:\CME_portable_new -WithState -WithTestSet
```

Copy that folder to the other computer and run `setup_env.bat` there. The `model/` folder must be included. Create `.venv` on the new machine. Do not copy the old `.venv`.

Train one model at a time. Example for the limb expert:

```powershell
.\.venv\Scripts\python.exe trainmodel/train_limb.py --epochs 100 --batch-size 2
```

The other scripts are `train_halo.py`, `train_stereo_panel.py`, `train_limb_longgap.py`, and `train_stereo_beacon.py`. A new run is saved under `model/<model name>/<date and time>/`. The default continues from the current model. The training images must be in `data/`. Check the new result before you replace the model the program uses.
