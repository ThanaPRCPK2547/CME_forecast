
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

import cv2
import numpy as np

# Primary image API for gui.bat and launch_date_range_gui.cmd.
# main_cme_gui.py calls fetch_operational_pair(); that function calls _get() through this URL.
# A backup API is not wired yet. Add it inside fetch_operational_pair(), and call it only when
# this API has no usable LASCO C2 frame. Do not add the backup URL in the GUI file.
API = "https://api.helioviewer.org/v2/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "data", "helioviewer_cache512")
PANEL = 512
DIFF_GAIN = 3.0
PREV_MIN_GAP = timedelta(minutes=5)
PREV_MAX_GAP = timedelta(minutes=40)
SOURCE_COR2A, SOURCE_C2 = 29, 4


def _get(endpoint, retries=4, **params):
    url = API + endpoint + "/?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "CMEs-model-v5 temporal input"})
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if data:
                return data
            last = RuntimeError(f"empty response from {endpoint}")
        except OSError as exc:
            last = exc
        time.sleep(2.0 * (attempt + 1))
    raise last


def closest_image(source_id, when):
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = os.path.join(CACHE_DIR, f"closest_{source_id}_{when:%Y%m%dT%H%M%S}.json")
    if os.path.exists(key):
        meta = json.load(open(key, encoding="utf-8"))
    else:
        meta = json.loads(_get("getClosestImage", date=when.strftime("%Y-%m-%dT%H:%M:%SZ"), sourceId=source_id))
        json.dump(meta, open(key, "w", encoding="utf-8"))
    return meta, datetime.strptime(meta["date"], "%Y-%m-%d %H:%M:%S")


def frames_compatible(current, previous):
    c = current.astype(np.float32)
    p = previous.astype(np.float32)
    m = (c > 5) & (p > 5)
    if m.sum() < 1000:
        return False
    ratio = float(np.median(p[m]) / max(np.median(c[m]), 1.0))
    extra_saturation = float((p[m] >= 250).mean() - (c[m] >= 250).mean())
    current_saturation = float((c[m] >= 250).mean())
    return 0.6 <= ratio <= 1.6 and extra_saturation <= 0.10 and current_saturation <= 0.5


def previous_image(source_id, current_time, current_panel=None, skip_flicker=False):
    seen = set()
    for back in (10, 12, 15, 20, 25, 30, 35, 40):
        meta, t = closest_image(source_id, current_time - timedelta(minutes=back))
        if meta["id"] in seen or not (PREV_MIN_GAP <= current_time - t <= PREV_MAX_GAP):
            continue
        seen.add(meta["id"])
        if current_panel is None or frames_compatible(current_panel, native_panel(meta["id"])):
            if skip_flicker and is_dim_flicker(source_id, meta["id"], t):
                continue
            return meta, t
    return None, None


FLICKER_RATIO = 1.06   # bright structures this much dimmer than BOTH neighbours = dim flicker frame
_flicker_cache = {}


def bright_ratio(frame, other):
    f, o = frame.astype(np.float32), other.astype(np.float32)
    v = (f > 5) & (o > 5)
    if v.sum() < 1000:
        return 1.0
    b = v & (f >= np.percentile(f[v], 90))
    return float(np.median(o[b]) / max(np.median(f[b]), 1.0))


def is_dim_flicker(source_id, image_id, t, panel=None):
    if image_id in _flicker_cache:
        return _flicker_cache[image_id]
    panel = native_panel(image_id) if panel is None else panel
    flags = []
    for step in (-12, 12):
        meta, tn = closest_image(source_id, t + timedelta(minutes=step))
        gap = abs(tn - t)
        if meta["id"] == image_id or not (PREV_MIN_GAP <= gap <= PREV_MAX_GAP):
            _flicker_cache[image_id] = False
            return False
        flags.append(bright_ratio(panel, native_panel(meta["id"])) > FLICKER_RATIO)
    _flicker_cache[image_id] = all(flags)
    return _flicker_cache[image_id]


LONG_GAP_MIN = timedelta(minutes=50)
LONG_GAP_MAX = timedelta(minutes=75)


def long_gap_previous(source_id, current_time, current_panel):
    seen = set()
    for back in (60, 55, 65, 50, 70, 75):
        meta, t = closest_image(source_id, current_time - timedelta(minutes=back))
        if meta["id"] in seen or not (LONG_GAP_MIN <= current_time - t <= LONG_GAP_MAX):
            continue
        seen.add(meta["id"])
        if frames_compatible(current_panel, native_panel(meta["id"])) and not is_dim_flicker(source_id, meta["id"], t):
            return meta, t
    return None, None


def native_panel(image_id):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{image_id}.png")
    if not os.path.exists(path):
        arr = cv2.imdecode(np.frombuffer(_get("downloadImage", id=image_id, format="png"), np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            raise RuntimeError(f"cannot decode Helioviewer image {image_id}")
        cv2.imwrite(path, cv2.resize(arr, (PANEL, PANEL), interpolation=cv2.INTER_AREA))
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def build_panel_channels(current, previous):
    cur = current.astype(np.float32)
    prev = previous.astype(np.float32)
    diff = cur - prev
    valid = cur > 5
    med = float(np.median(diff[valid])) if valid.any() else 0.0
    ch_diff = np.clip(128.0 + DIFF_GAIN * (diff - med), 0, 255)
    return np.dstack([cur, ch_diff, prev]).astype(np.uint8)


def build_input(cur_stereo, cur_lasco, prev_stereo, prev_lasco):
    return np.hstack([build_panel_channels(cur_stereo, prev_stereo), build_panel_channels(cur_lasco, prev_lasco)])


STEREO_MAX_OFFSET = timedelta(minutes=20)
LASCO_MAX_REQUEST_OFFSET = timedelta(minutes=30)
SEAM_ARTIFACT_MAX = 0.30


def seam_artifact_score(comp):
    d = cv2.GaussianBlur(comp[:, 512:, 1].astype(np.float32) - 128.0, (7, 7), 0)
    g = np.zeros_like(d)
    g[:, 6:-6] = d[:, 12:] - d[:, :-12]
    g[comp[:, 512:, 0] <= 3] = 0
    ys = np.arange(g.shape[0])
    xs = np.argmax(np.abs(g[:, 20:-20]), axis=1) + 20
    amp = g[ys, xs]
    keep = np.abs(amp) >= 10
    if keep.sum() < 50:
        return 0.0
    y, x, sg = ys[keep], xs[keep], np.sign(amp[keep])
    rng = np.random.default_rng(0)
    best = 0.0
    for _ in range(300):
        i, j = rng.choice(len(y), 2, replace=False)
        if y[i] == y[j]:
            continue
        a = (x[j] - x[i]) / (y[j] - y[i])
        if abs(a) > 0.5:
            continue
        inl = np.abs(x - (a * y + (x[i] - a * y[i]))) <= 4
        s = sg[inl]
        best = max(best, inl.sum() / g.shape[0] * max((s > 0).mean(), (s < 0).mean()))
    return float(best)




def fetch_operational_pair(request_time):
    m_l, t_l = closest_image(SOURCE_C2, request_time)
    request_offset = abs(t_l - request_time)
    if request_offset > LASCO_MAX_REQUEST_OFFSET:
        return None, {"lasco_id": m_l["id"], "lasco_time": f"{t_l:%Y-%m-%d %H:%M:%S}",
                      "lasco_request_offset_min": round(request_offset.total_seconds() / 60, 2),
                      "skip_reason": "closest C2 observation is more than 30 min from requested time"}
    cur_l = native_panel(m_l["id"])
    if is_dim_flicker(SOURCE_C2, m_l["id"], t_l, cur_l):
        return None, {"lasco_id": m_l["id"], "lasco_time": f"{t_l:%Y-%m-%d %H:%M:%S}",
                      "skip_reason": "C2 frame is a dim flicker (dimmer than both neighbours)"}
    p_l, tp_l = previous_image(SOURCE_C2, t_l, cur_l, skip_flicker=True)
    meta = {"lasco_id": m_l["id"], "lasco_time": f"{t_l:%Y-%m-%d %H:%M:%S}",
            "lasco_request_offset_min": round(request_offset.total_seconds() / 60, 2),
            "lasco_prev_id": None if p_l is None else p_l["id"],
            "lasco_gap_min": None if tp_l is None else round((t_l - tp_l).total_seconds() / 60, 1),
            "stereo_id": None, "stereo_time": None, "stereo_available": False}
    if p_l is None:
        return None, meta
    blank = np.zeros_like(cur_l)
    cur_s = prev_s = blank
    try:
        m_s, t_s = closest_image(SOURCE_COR2A, t_l)
        if abs(t_s - t_l) <= STEREO_MAX_OFFSET:
            c_s = native_panel(m_s["id"])
            p_s, tp_s = previous_image(SOURCE_COR2A, t_s, c_s)
            if p_s is not None:
                cur_s, prev_s = c_s, native_panel(p_s["id"])
                meta.update({"stereo_id": m_s["id"], "stereo_time": f"{t_s:%Y-%m-%d %H:%M:%S}",
                             "stereo_available": True})
            else:
                meta["stereo_reason"] = "no compatible previous COR2 frame"
        else:
            meta["stereo_reason"] = f"closest COR2 frame {t_s} is more than 20 min from C2"
    except Exception as exc:  # COR2 query failure must not stop the LASCO path
        meta["stereo_reason"] = f"COR2 query failed: {exc}"
    return build_input(cur_s, cur_l, prev_s, native_panel(p_l["id"])), meta


def fetch_temporal_pair(stereo_time, lasco_time=None, stereo_id=None, lasco_id=None):
    meta = {}
    if stereo_id is None:
        m_s, t_s = closest_image(SOURCE_COR2A, stereo_time)
    else:
        m_s, t_s = {"id": stereo_id}, stereo_time
    if lasco_id is None:
        m_l, t_l = closest_image(SOURCE_C2, lasco_time or t_s)
    else:
        m_l, t_l = {"id": lasco_id}, lasco_time
    cur_s, cur_l = native_panel(m_s["id"]), native_panel(m_l["id"])
    p_s, tp_s = previous_image(SOURCE_COR2A, t_s, cur_s)
    p_l, tp_l = previous_image(SOURCE_C2, t_l, cur_l)
    meta.update({
        "stereo_id": m_s["id"], "stereo_time": f"{t_s:%Y-%m-%d %H:%M:%S}",
        "lasco_id": m_l["id"], "lasco_time": f"{t_l:%Y-%m-%d %H:%M:%S}",
        "stereo_prev_id": None if p_s is None else p_s["id"],
        "lasco_prev_id": None if p_l is None else p_l["id"],
        "stereo_gap_min": None if tp_s is None else round((t_s - tp_s).total_seconds() / 60, 1),
        "lasco_gap_min": None if tp_l is None else round((t_l - tp_l).total_seconds() / 60, 1),
        "lasco_rotation": m_l.get("rotation"), "stereo_rotation": m_s.get("rotation"),
    })
    if p_s is None or p_l is None:
        return None, meta
    comp = build_input(cur_s, cur_l, native_panel(p_s["id"]), native_panel(p_l["id"]))
    return comp, meta


# ---------------------------------------------------------------------------
# Production input resolution (models trained on these composites are the defaults)
# ---------------------------------------------------------------------------
TAG_KEY, TAG_VALUE = "cme_input", "temporal_v1"
RESOLVED_DIR = os.path.join(ROOT, "data", "temporal_cache")


class TemporalInputUnavailable(RuntimeError):
    pass


def is_temporal_composite(path):
    if not str(path).lower().endswith(".png") or not os.path.exists(path):
        return False
    try:
        from PIL import Image
        with Image.open(path) as im:
            return getattr(im, "text", {}).get(TAG_KEY) == TAG_VALUE
    except OSError:
        return False


def save_composite(path, comp_rgb):
    from PIL import Image, PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text(TAG_KEY, TAG_VALUE)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray(comp_rgb).save(path, pnginfo=info)


def resolve_model_input(image_path):
    if is_temporal_composite(image_path):
        return image_path
    stem = os.path.splitext(os.path.basename(image_path))[0]
    out = os.path.join(RESOLVED_DIR, f"{stem}_d4c2A_temporal.png")
    if is_temporal_composite(out):
        return out
    import re
    m = re.search(r"(\d{8})_(\d{6})", stem) or re.search(r"(\d{8})_(\d{4})", stem)
    if not m:
        raise TemporalInputUnavailable(f"no observation time in filename {image_path!r}")
    fmt = "%Y%m%d%H%M%S" if len(m.group(2)) == 6 else "%Y%m%d%H%M"
    when = datetime.strptime(m.group(1) + m.group(2), fmt)
    try:
        comp, meta = fetch_temporal_pair(when)
    except OSError as exc:
        raise TemporalInputUnavailable(f"Helioviewer unreachable for {when}: {exc}") from exc
    if comp is None:
        raise TemporalInputUnavailable(f"no compatible previous frame within 40 min for {when}: {meta}")
    save_composite(out, comp)
    return out
