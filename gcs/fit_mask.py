
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import json
import os

import cv2
import numpy as np

from cme.cme_parameters import extract_timestamp_from_filename, get_instrument_scales
from cme.cme_pipeline import MIN_GCS_EVIDENCE_PX, STEREO_LASCO_MAX_AREA_RATIO, STEREO_LASCO_MIN_AREA_RATIO
from gcs.gcs_automation import (
    GCSAutomation, disambiguate_masks_via_epipolar_geometry,
    filter_small_components, get_stereo_ephemeris,
)

PARAMS = ("lon", "lat", "tilt", "half_angle", "aspect_ratio", "height")


def read_mask_jpg(path):
    # The only accepted input is a JPEG mask: left half STEREO, right half LASCO.
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".jpg", ".jpeg"):
        raise ValueError("input must be a mask.jpg (JPEG only)")
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("cannot read mask.jpg: " + path)
    if raw.ndim == 3:
        raw = raw[..., :3].max(axis=2)
    if raw.shape[1] < raw.shape[0]:
        raise ValueError("mask.jpg must be the combined mask, STEREO on the left and LASCO on the right")
    if raw.shape != (512, 1024):
        raw = cv2.resize(raw, (1024, 512), interpolation=cv2.INTER_NEAREST)
    if int(raw.max()) <= 10:
        labels = np.rint(raw).astype(np.uint8)
        labels[~np.isin(labels, (0, 1, 2))] = 0
        return labels
    out = np.zeros(raw.shape[:2], np.uint8)
    cme = raw > 127
    mid = raw.shape[1] // 2
    out[:, :mid][cme[:, :mid]] = 2
    out[:, mid:][cme[:, mid:]] = 1
    return out


def panels_from_mask(labels, when):
    r_sun_stereo, r_sun_lasco, _, _ = get_instrument_scales("_temporal")
    stereo_lon, stereo_lat = get_stereo_ephemeris(when)
    mask_sta = cv2.resize(np.isin(labels[:, :512], (1, 2)).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST)
    mask_lasco = cv2.resize(np.isin(labels[:, 512:], (1, 2)).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST)
    cv2.circle(mask_sta, (256, 256), 25 if r_sun_stereo < 25.0 else 44, 0, -1)
    cv2.circle(mask_lasco, (256, 256), 44, 0, -1)
    mask_sta = filter_small_components(mask_sta, min_size=100)
    mask_lasco = filter_small_components(mask_lasco, min_size=100)
    mask_sta, mask_lasco = disambiguate_masks_via_epipolar_geometry(
        mask_sta, mask_lasco, r_sun_stereo, r_sun_lasco, stereo_lon, stereo_lat)
    if max(int((mask_sta > 0).sum()), int((mask_lasco > 0).sum())) < MIN_GCS_EVIDENCE_PX:
        mask_sta = np.zeros_like(mask_sta)
        mask_lasco = np.zeros_like(mask_lasco)
    lasco_px = int((mask_lasco > 0).sum())
    stereo_px = int((mask_sta > 0).sum())
    if lasco_px > 0 and (stereo_px > STEREO_LASCO_MAX_AREA_RATIO * lasco_px or 0 < stereo_px < STEREO_LASCO_MIN_AREA_RATIO * lasco_px):
        mask_sta = np.zeros_like(mask_sta)
    return mask_sta, mask_lasco, r_sun_stereo, r_sun_lasco, stereo_lon


def fit_mask(path):
    labels = read_mask_jpg(path)
    when = extract_timestamp_from_filename(os.path.basename(path))
    mask_sta, mask_lasco, r_sun_stereo, r_sun_lasco, stereo_lon = panels_from_mask(labels, when)
    engine = GCSAutomation(stereo_lon=stereo_lon, lasco_lon=0.0)
    # force_halo stays off: the GCS fit decides Limb or Full Halo from the mask itself.
    fitted = engine.fit(mask_sta, mask_lasco, r_sun_stereo=r_sun_stereo, r_sun_lasco=r_sun_lasco,
                        max_iter=30, obs_time=when, force_halo=False)
    hazard = engine.assess_earth_hazard(fitted)
    found = fitted.get("status") != "empty_mask" and fitted.get("height", 0.0) > 0.0
    row = {
        "mask": os.path.abspath(path),
        "image_time_utc": when.strftime("%Y-%m-%d %H:%M:%S") if when else None,
        "cme_type": ("Full Halo" if fitted.get("is_halo_mode") else "Limb") if found else "nan",
        "hazard_level": hazard["hazard_level"] if found else "nan",
    }
    for name in PARAMS:
        row[name] = float(fitted[name]) if found else None
    row["mean_iou"] = float(fitted["mean_iou"]) if found else None
    return row


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: python -m gcs.fit_mask mask.jpg")
    row = fit_mask(argv[1])
    out = os.path.splitext(argv[1])[0] + "_gcs.json"
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(row, handle, ensure_ascii=False, indent=2)
    print("cme_type:", row["cme_type"])
    print("hazard_level:", row["hazard_level"])
    for name in PARAMS:
        value = row[name]
        print(f"{name}: {value if value is not None else 'nan'}")
    print("mean_iou:", row["mean_iou"] if row["mean_iou"] is not None else "nan")
    print("saved:", out)
    return row


if __name__ == "__main__":
    main(_sys.argv)
