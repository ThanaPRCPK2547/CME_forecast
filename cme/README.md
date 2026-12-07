# CME detection and tracking

Open the main window with `gui.bat`, or the Tracker with `tracker.bat`, from the project folder. For a date range without the background collector, use `launch_date_range_gui.cmd`.

| File | What it does |
|---|---|
| `main_cme_gui.py` | Window to pick a time, download images, and view the detection and the GCS fit |
| `cme_pipeline.py` | Loads the models, finds the CME, and hands the mask to the GCS fit |
| `cme_parameters.py` | Measures position angle, width, leading edge, and speed |
| `temporal_input.py` | Downloads an image pair and builds current, difference, and previous channels |
| `download_output.py` | Builds the time list and creates one output folder per image date |
| `cme_operations.py` | Follows an event across frames and uses the slow-CME fallback |
| `cme_arrival.py` | Estimates arrival time with DBM and ElEvo |
| `cme_background_service.py` | Background download and detection |
| `realtime_cme_monitor.py` | Fetches and processes the latest images once |
| `gistda_web_server.py` | Web server for the Tracker page |
| `cme_runtime.py` | Keeps a single window open and manages how long it stays up |

From the project folder:

```powershell
python -m cme.main_cme_gui --select-range
python -m cme.gistda_web_server --viewer-only --port 8766
python -m cme.cme_background_service --once
```

Model files are in `../model/`. Data is in `../data/`. Downloads go to `../output_results/<image date UTC>/`. The 3D shape code is in `../gcs/`. Training scripts are in `../trainmodel/`.
