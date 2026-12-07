from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)


import json
import os
import re
import threading
import time
import traceback
from datetime import datetime, timedelta
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(ROOT, "web")
CACHE_DIR = os.path.join(ROOT, "output_results", "web")
QUEUE_DIRS = (
    os.path.join(ROOT, "data", "daily_incoming"),
    os.path.join(ROOT, "data", "realtime"),
    os.path.join(ROOT, "data", "test"),
    os.path.join(ROOT, "data", "daily_dataset"),
)

CATALOG_JSON_PATH = os.path.join(ROOT, "data", "cme_events_catalog.json")

_lock = threading.Lock()
_pipeline = None
_catalog = []
_unusable_rels = set()
_busy = False
_last_error = ""
_last_cycle = None
VIEWER_ONLY = False
_retrain_running = False
_forecast = {
    "product": "Solar flare forecast",
    "outlook": "Quiet",
    "earth_watch": False,
    "events": 0,
    "updated_at": None,
    "next_cycle_at": None,
}
RETRAIN_HOURS = 24
LIVE_FETCH_SEC = 30 * 60
QUEUE_TICK_SEC = 45
GOES_FLARES_URL = "https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json"
_flares_cache = {"t": 0.0, "items": []}
FLARE_TTL_SEC = 300


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _first(*values):
    for value in values:
        if value is not None and value != "":
            return value
    return None


def repair_timestamp(ts):
    if not ts:
        return ts
    text = str(ts).strip()
    match = re.match(r"^(\d{4}-\d{2}-\d{2})[ T](\d{1,2}):(\d{2,3}):(\d{2})$", text)
    if match and len(match.group(3)) == 3:
        return f"{match.group(1)} {int(match.group(2)):02d}:{match.group(3)[:2]}:{match.group(4)}"
    return text.replace("T", " ")


def normalize_catalog_item(raw):
    if not isinstance(raw, dict):
        return None
    lon = _first(raw.get("gcs_lon"), raw.get("gcs_lon_deg"))
    lat = _first(raw.get("gcs_lat"), raw.get("gcs_lat_deg"))
    height = _first(raw.get("gcs_height"), raw.get("gcs_height_rs"))
    half = _first(raw.get("gcs_half_angle"), raw.get("gcs_half_angle_deg"))
    ts = repair_timestamp(_first(raw.get("timestamp_str"), raw.get("observation_time_utc"), raw.get("target_time_utc")))
    hazard = _first(raw.get("gcs_hazard_level"), raw.get("earth_hazard_level"))
    vel = _first(raw.get("gcs_3d_velocity"), raw.get("velocity_2d"), raw.get("velocity_kms"))
    rel = _first(raw.get("rel"), raw.get("image_path"))
    if rel:
        rel = str(rel).replace("\\", "/")
        if os.path.isabs(rel):
            try:
                rel = os.path.relpath(rel, ROOT).replace("\\", "/")
            except ValueError:
                pass
    directed = raw.get("gcs_earth_directed")
    if directed is None:
        hz = str(hazard or "").upper()
        directed = any(token in hz for token in ("HIGH", "SEVERE", "DIRECT", "GLANC", "MODERATE", "WATCH"))
    item = dict(raw)
    item.update({
        "gcs_lon": lon,
        "gcs_lat": lat,
        "gcs_height": height,
        "gcs_half_angle": half,
        "timestamp_str": ts,
        "gcs_hazard_level": hazard,
        "gcs_3d_velocity": vel,
        "velocity_2d": _first(raw.get("velocity_2d"), raw.get("velocity_kms")),
        "angular_width": _first(raw.get("angular_width"), raw.get("angular_width_deg")),
        "gcs_earth_directed": bool(directed),
        "rel": rel,
        "filename": raw.get("filename") or (os.path.basename(rel) if rel else None),
    })
    return json_safe(item)


def load_persisted_catalog():
    if not os.path.isfile(CATALOG_JSON_PATH):
        return []
    try:
        with open(CATALOG_JSON_PATH, encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception as exc:
        print(f"[gistda-web] catalog JSON skipped: {exc}")
        return []
    if not isinstance(raw, list):
        return []
    return [item for item in (normalize_catalog_item(row) for row in raw) if item]


def upsert_catalog(item):
    item = normalize_catalog_item(item) or item
    rel = item.get("rel")
    eid = item.get("event_id")
    kept = []
    for prev in _catalog:
        if rel and prev.get("rel") == rel:
            continue
        if eid and prev.get("event_id") == eid:
            continue
        kept.append(prev)
    _catalog[:] = [item] + kept
    return item


def seed_catalog():
    persisted = load_persisted_catalog()
    if not persisted:
        return
    latest = {}
    extras = []
    for item in persisted:
        key = item.get("event_id")
        if not key:
            extras.append(item)
            continue
        prev = latest.get(key)
        prev_i = int(prev.get("frame_index") or 0) if prev else -1
        cur_i = int(item.get("frame_index") or 0)
        if prev is None or cur_i >= prev_i:
            latest[key] = item
    live_rels = {p.get("rel") for p in _catalog if p.get("rel")}
    live_ids = {p.get("event_id") for p in _catalog if p.get("event_id")}
    incoming = [row for row in list(latest.values()) + extras
                if row.get("rel") not in live_rels and row.get("event_id") not in live_ids]
    if incoming:
        _catalog.extend(incoming)
        print(f"[gistda-web] seeded catalog from JSON: +{len(incoming)} events (total {len(_catalog)})")


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from cme.cme_pipeline import CMEAutomationPipeline
        _pipeline = CMEAutomationPipeline(enable_gcs=True)
    return _pipeline


def list_queue():
    rows = []
    seen = set()
    for folder in QUEUE_DIRS:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            path = os.path.normpath(os.path.join(folder, name))
            if path in seen:
                continue
            seen.add(path)
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            rows.append({
                "name": name,
                "rel": rel,
                "folder": os.path.basename(folder),
                "mtime": datetime.fromtimestamp(os.path.getmtime(path)).isoformat(sep=" ", timespec="seconds"),
                "bytes": os.path.getsize(path),
            })
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    return rows


def allowed_image(rel_path):
    if not rel_path or ".." in rel_path.replace("\\", "/"):
        return None
    abs_path = os.path.normpath(os.path.join(ROOT, rel_path.replace("/", os.sep)))
    if not abs_path.startswith(ROOT):
        return None
    if not os.path.isfile(abs_path):
        return None
    if not abs_path.lower().endswith((".jpg", ".jpeg", ".png")):
        return None
    return abs_path


def save_jpeg(rgb, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb
    cv2.imwrite(dest, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def run_one(rel_path, save_plot=False):
    global _last_error
    abs_path = allowed_image(rel_path)
    if abs_path is None:
        raise ValueError("Image is outside the allowed data folders.")
    pipe = get_pipeline()
    packed = pipe.process_image(abs_path, save_overlay=save_plot, return_visuals=True)
    params = normalize_catalog_item(json_safe(packed["params"])) or json_safe(packed["params"])
    stem = os.path.splitext(os.path.basename(abs_path))[0]
    orig_p = os.path.join(CACHE_DIR, f"{stem}_orig.jpg")
    mask_p = os.path.join(CACHE_DIR, f"{stem}_mask.jpg")
    unet_p = os.path.join(CACHE_DIR, f"{stem}_unet.jpg")
    gcs_p = os.path.join(CACHE_DIR, f"{stem}_gcs.jpg")
    save_jpeg(packed["original"], orig_p)
    mask_rgb = cv2.applyColorMap((packed["mask"] * 80).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    save_jpeg(cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB), mask_p)
    if packed["unet_overlay"] is not None:
        save_jpeg(packed["unet_overlay"], unet_p)
    if packed["gcs_overlay"] is not None:
        save_jpeg(packed["gcs_overlay"], gcs_p)
    params["images"] = {
        "original": f"/media/{stem}_orig.jpg",
        "mask": f"/media/{stem}_mask.jpg",
        "unet": f"/media/{stem}_unet.jpg",
        "gcs": f"/media/{stem}_gcs.jpg",
    }
    params["rel"] = rel_path.replace("\\", "/")
    upsert_catalog(params)
    _last_error = ""
    return params


def run_queue(limit=10):
    results = []
    known = {c.get("rel") for c in _catalog}
    for item in list_queue():
        rel = item["rel"]
        if rel in known or rel in _unusable_rels:
            continue
        try:
            results.append(run_one(rel, save_plot=False))
        except Exception as exc:
            if exc.__class__.__name__ == "TemporalInputUnavailable":
                _unusable_rels.add(rel)
                print(f"[gistda-web] skip {rel}: no running-difference pair")
                continue
            raise
        if len(results) >= limit:
            break
    return results


def _cycle_stamp():
    return datetime.now().replace(microsecond=0)


def fetch_goes_flares():
    now = time.time()
    if _flares_cache["items"] and now - _flares_cache["t"] < FLARE_TTL_SEC:
        return _flares_cache["items"]
    req = Request(GOES_FLARES_URL, headers={"User-Agent": "GISTDA-Tracker/1.0"})
    with urlopen(req, timeout=20) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    items = []
    for row in raw or []:
        peak = row.get("max_time") or row.get("begin_time")
        cls = row.get("max_class") or row.get("begin_class") or "?"
        if not peak:
            continue
        items.append({
            "cls": cls,
            "peak": peak,
            "begin": row.get("begin_time"),
            "end": row.get("end_time"),
            "region": row.get("active_region") or row.get("num_region") or "",
        })
    items.sort(key=lambda r: r["peak"], reverse=True)
    _flares_cache["t"] = now
    _flares_cache["items"] = items
    return items


def refresh_forecast():
    global _forecast
    earth = any(bool(p.get("gcs_earth_directed")) for p in _catalog)
    hazards = [str(p.get("gcs_hazard_level") or "").upper() for p in _catalog]
    outlook = "Quiet"
    if earth:
        outlook = "Watch"
    if any("HIGH" in h or "SEVERE" in h for h in hazards):
        outlook = "High"
    now = _cycle_stamp()
    nxt = None
    if _last_cycle:
        nxt = (_last_cycle + timedelta(hours=RETRAIN_HOURS)).isoformat(sep=" ", timespec="minutes")
    _forecast = {
        "product": "Solar flare forecast",
        "outlook": outlook,
        "earth_watch": earth,
        "events": len(_catalog),
        "updated_at": now.isoformat(sep=" ", timespec="minutes"),
        "next_cycle_at": nxt,
    }
    return _forecast


def _run_locked(fn, *args, **kwargs):
    global _busy, _last_error
    with _lock:
        if _busy:
            return None
        _busy = True
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        _last_error = str(exc)
        traceback.print_exc()
        return None
    finally:
        _busy = False


def _maybe_retrain():
    global _last_cycle, _retrain_running
    if _retrain_running:
        return
    now = datetime.now()
    if _last_cycle and (now - _last_cycle) < timedelta(hours=RETRAIN_HOURS):
        return
    _retrain_running = True
    try:
        from trainmodel.daily_cme_retrainer import run_full_daily_workflow
        run_full_daily_workflow(hours_back=RETRAIN_HOURS, min_val_dice=0.8000)
    except Exception as exc:
        print(f"[gistda-web] daily cycle skipped: {exc}")
    finally:
        _retrain_running = False
        _last_cycle = _cycle_stamp()
        refresh_forecast()


def _maybe_live_fetch():
    try:
        from cme.realtime_cme_monitor import fetch_helioviewer_composite
        fetch = fetch_helioviewer_composite(os.path.join(ROOT, "data", "realtime"))
        rel = os.path.relpath(fetch["image_path"], ROOT).replace("\\", "/")
        _run_locked(run_one, rel, False)
    except Exception as exc:
        print(f"[gistda-web] live ingest skipped: {exc}")


def background_worker():
    last_live = 0.0
    while True:
        try:
            known = {c.get("rel") for c in _catalog}
            pending = [q for q in list_queue() if q["rel"] not in known and q["rel"] not in _unusable_rels]
            if pending:
                _run_locked(get_pipeline)
                _run_locked(run_queue, 1)
            now = time.time()
            if now - last_live >= LIVE_FETCH_SEC:
                last_live = now
                _maybe_live_fetch()
            _maybe_retrain()
            refresh_forecast()
        except Exception as exc:
            print(f"[gistda-web] background tick: {exc}")
        time.sleep(QUEUE_TICK_SEC)


def start_background():
    global _last_cycle
    if _last_cycle is None:
        _last_cycle = _cycle_stamp()
    refresh_forecast()
    t = threading.Thread(target=background_worker, name="gistda-forecast", daemon=True)
    t.start()
    return t


class GistdaHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def end_headers(self):
        # The tracker window keeps its browser profile; make it always load the current page
        if not urlparse(self.path).path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        msg = (fmt % args).encode("ascii", "replace").decode("ascii")
        print(f"[gistda-web] {msg}")

    def _json(self, payload, code=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8") or "{}")

    def do_GET(self):
        if VIEWER_ONLY and urlparse(self.path).path.startswith('/api/'):
            # The detached collector owns the catalogue. Reload updates without
            # running inference, ingestion or retraining inside the viewer.
            with _lock:
                _catalog[:] = load_persisted_catalog()
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            self.path = "/gistda_ops.html"
            return SimpleHTTPRequestHandler.do_GET(self)
        if path == "/api/status":
            collector_status = {}
            if VIEWER_ONLY:
                try:
                    with open(os.path.join(ROOT, 'data', 'operations', 'status.json'), encoding='utf-8') as stream:
                        collector_status = json.load(stream)
                except (OSError, ValueError):
                    collector_status = {'data_stale': True, 'last_error': 'Collector status is not available yet.'}
            limb = os.path.exists(os.path.join(ROOT, 'model', "cme_unet_best.pth"))
            halo = os.path.exists(os.path.join(ROOT, 'model', "cme_unet_halo_v2.pth"))
            return self._json({
                "ok": True,
                "brand": "GISTDA CME Watch",
                "pipeline_loaded": _pipeline is not None,
                "busy": _busy,
                "device": None if _pipeline is None else str(_pipeline.device),
                "limb_checkpoint": limb,
                "halo_checkpoint": halo,
                "queue_count": len(list_queue()),
                "catalog_count": len(_catalog),
                "last_error": _last_error,
                "viewer_only": VIEWER_ONLY,
                "collector": collector_status,
            })
        if path == "/api/queue":
            return self._json({"ok": True, "items": list_queue()})
        if path == "/api/catalog":
            return self._json({"ok": True, "items": _catalog})
        if path == "/api/forecast":
            return self._json({"ok": True, **refresh_forecast()})
        if path == "/api/flares":
            try:
                return self._json({"ok": True, "source": "GOES X-ray · 7 days", "items": fetch_goes_flares()})
            except Exception as exc:
                return self._json({"ok": False, "error": str(exc), "items": _flares_cache["items"]}, 502)
        if path.startswith("/media/"):
            name = os.path.basename(path)
            fpath = os.path.join(CACHE_DIR, name)
            if not os.path.isfile(fpath):
                self.send_error(404)
                return
            with open(fpath, "rb") as fh:
                data = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        return SimpleHTTPRequestHandler.do_GET(self)

    def do_POST(self):
        global _busy, _last_error
        if VIEWER_ONLY:
            return self._json({'ok': False, 'error': 'Tracker viewer: data collection runs independently.'}, 403)
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()
            if _busy and path != "/api/status":
                return self._json({"ok": False, "error": "Pipeline is already running."}, 409)
            with _lock:
                _busy = True
                try:
                    if path == "/api/warm":
                        get_pipeline()
                        return self._json({"ok": True, "device": str(_pipeline.device)})
                    if path == "/api/run":
                        rel = body.get("rel") or body.get("path")
                        item = run_one(rel, save_plot=False)
                        return self._json({"ok": True, "item": item})
                    if path == "/api/run-queue":
                        limit = int(body.get("limit") or 8)
                        items = run_queue(limit=max(1, min(limit, 20)))
                        return self._json({"ok": True, "items": items})
                    if path == "/api/live":
                        from cme.realtime_cme_monitor import fetch_helioviewer_composite
                        fetch = fetch_helioviewer_composite(os.path.join(ROOT, "data", "realtime"))
                        rel = os.path.relpath(fetch["image_path"], ROOT).replace("\\", "/")
                        item = run_one(rel, save_plot=False)
                        item["helioviewer"] = json_safe(fetch)
                        return self._json({"ok": True, "item": item})
                finally:
                    _busy = False
            self.send_error(404)
        except Exception as exc:
            _busy = False
            _last_error = str(exc)
            traceback.print_exc()
            return self._json({"ok": False, "error": str(exc)}, 500)


def main(host="127.0.0.1", port=8765, viewer_only=False):
    global VIEWER_ONLY
    VIEWER_ONLY = viewer_only
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(WEB_DIR, exist_ok=True)
    seed_catalog()
    refresh_forecast()
    if not viewer_only:
        start_background()
    server = ThreadingHTTPServer((host, port), GistdaHandler)
    print(f"GISTDA CME Watch  http://{host}:{port}/")
    server.serve_forever()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--viewer-only', action='store_true')
    args = parser.parse_args()
    main(port=args.port, viewer_only=args.viewer_only)
