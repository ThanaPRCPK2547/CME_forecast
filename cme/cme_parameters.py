
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import cv2
from datetime import datetime
import re

# Standard Solar Radius in kilometers
R_SUN_KM = 696340.0
PANEL_PX = 512


def resize_to_512(img, size=PANEL_PX):
    if img is None or getattr(img, "size", 0) == 0:
        return img
    if img.shape[0] == size and img.shape[1] == size:
        return img
    if img.ndim == 2:
        interp = cv2.INTER_NEAREST if np.issubdtype(img.dtype, np.integer) and int(img.max(initial=0)) <= 3 else cv2.INTER_LINEAR
    else:
        interp = cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def split_to_512_panels(rgb):
    if rgb is None or getattr(rgb, "size", 0) == 0:
        blank = np.zeros((PANEL_PX, PANEL_PX, 3), dtype=np.uint8)
        return blank, blank.copy()
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    h, w = rgb.shape[:2]
    mid = w // 2 if w >= h else w
    left = resize_to_512(rgb[:, :mid] if w >= h else rgb)
    right = resize_to_512(rgb[:, mid:] if w >= h else rgb)
    return left, right


def stack_512_composite(left_bgr, right_bgr):
    left = resize_to_512(left_bgr)
    right = resize_to_512(right_bgr)
    if left.ndim == 2:
        left = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    if right.ndim == 2:
        right = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)
    return np.hstack([left, right])

def extract_timestamp_from_filename(filename):
    match = re.search(r'(\d{8}_\d{6})', filename)
    if match:
        dt_str = match.group(1)
        return datetime.strptime(dt_str, '%Y%m%d_%H%M%S')
    match_short = re.search(r'(\d{8}_\d{4})', filename)
    if match_short:
        dt_str = match_short.group(1)
        return datetime.strptime(dt_str, '%Y%m%d_%H%M')
    return None

def get_instrument_scales(filename):
    fn_lower = filename.lower()
    if "d4c2a" in fn_lower or "_temporal" in fn_lower or ("stereo" in fn_lower and "lasco-c2" not in fn_lower):
        r_sun_stereo = 17.07
        fov_stereo = 15.0
    else:
        r_sun_stereo = 40.0
        fov_stereo = 6.4
    r_sun_lasco = 40.0
    fov_lasco = 6.4
    return r_sun_stereo, r_sun_lasco, fov_stereo, fov_lasco

def compute_cme_parameters(cme_mask, center=None, r_sun_pixels=40.0):
    h, w = cme_mask.shape
    if center is None:
        cx, cy = w / 2.0, h / 2.0
    else:
        cx, cy = center

    cme_mask = (cme_mask > 0).astype(np.uint8)
    if np.sum(cme_mask) > 100:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cme_mask, connectivity=8)
        clean_mask = np.zeros_like(cme_mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= 50:
                clean_mask[labels == i] = 1
        if np.sum(clean_mask) > 0:
            cme_mask = clean_mask

    y_indices, x_indices = np.where(cme_mask == 1)
    
    if len(x_indices) == 0:
        return {
            'central_pa': None,
            'angular_width': 0.0,
            'leading_edge_r': 0.0,
            'cme_pixel_count': 0,
            'quadrant_count': 0,
            'is_full_halo': False,
            'is_halo': False
        }

    # Relative coordinates from sun center
    dx = x_indices - cx
    dy = cy - y_indices  # Invert y so positive is Up/North

    # Radial distances in Solar Radii (R_sun)
    r_pixels = np.sqrt(dx**2 + dy**2)
    r_sun_units = r_pixels / r_sun_pixels
    # 99th percentile radial distance to prevent single-pixel noise from blowing up apex height
    leading_edge_r = float(np.percentile(r_sun_units, 99.0)) if len(r_sun_units) >= 100 else float(np.max(r_sun_units))

    # Angles in degrees counter-clockwise from Solar North (0 deg)
    # North (0, +y): 0 deg
    # East (-x, 0): 90 deg
    # South (0, -y): 180 deg
    # West (+x, 0): 270 deg
    angles = (np.degrees(np.arctan2(-dx, dy)) + 360.0) % 360.0

    # Multi-quadrant coverage analysis (require >= 5 px or 0.5% of total CME pixels)
    min_quad_px = max(5, int(0.005 * len(angles)))
    q1 = np.sum((angles >= 0.0) & (angles < 90.0)) >= min_quad_px
    q2 = np.sum((angles >= 90.0) & (angles < 180.0)) >= min_quad_px
    q3 = np.sum((angles >= 180.0) & (angles < 270.0)) >= min_quad_px
    q4 = np.sum((angles >= 270.0) & (angles < 360.0)) >= min_quad_px
    quadrant_count = int(q1) + int(q2) + int(q3) + int(q4)

    # Calculate Circular Mean for Central PA
    sin_sum = np.sum(np.sin(np.radians(angles)))
    cos_sum = np.sum(np.cos(np.radians(angles)))
    mean_angle_rad = np.arctan2(sin_sum, cos_sum)
    central_pa = (np.degrees(mean_angle_rad) + 360.0) % 360.0

    # Calculate Angular Width
    # Check angle distribution across 360 bins (min 2 px to count active bin)
    angle_hist, _ = np.histogram(angles, bins=360, range=(0, 360))
    active_bins = np.where(angle_hist >= 2)[0]
    
    if len(active_bins) == 0:
        angular_width = 0.0
    else:
        # Find maximum angular gap to handle wrap-around across 0/360 degrees
        sorted_angles = np.sort(angles)
        gaps = np.diff(sorted_angles)
        wrap_around_gap = (360.0 - sorted_angles[-1]) + sorted_angles[0]
        all_gaps = np.append(gaps, wrap_around_gap)
        
        max_gap = np.max(all_gaps)
        angular_width = 360.0 - max_gap

    # Full Halo: >= 3 quadrants AND (AW >= 200 with the occupied bins covering >= half of it, OR active
    # bins >= 200). Same fill rule as cme_pipeline.evaluate_raw_halo_trigger (owner decision 2026-10-07);
    # touching 4 quadrants alone no longer counts.
    is_full_halo = bool(quadrant_count >= 3 and ((angular_width >= 200.0 and len(active_bins) >= 0.5 * angular_width)
                                                 or len(active_bins) >= 200))
    # No AW 90-260 exclusion since 2026-10-05 (owner decision; see cme_pipeline.evaluate_raw_halo_trigger).
    is_halo = is_full_halo or angular_width >= 360.0 or len(active_bins) >= 300

    return {
        'central_pa': float(round(central_pa, 1)) if not is_halo else "Halo",
        'angular_width': float(round(angular_width, 1)),
        'leading_edge_r': float(round(leading_edge_r, 2)),
        'cme_pixel_count': int(len(x_indices)),
        'quadrant_count': quadrant_count,
        'is_full_halo': is_full_halo,
        'is_halo': is_halo
    }

def calculate_cme_velocity(param_list):
    valid_indices = [i for i, p in enumerate(param_list) if p.get('timestamp') and p.get('leading_edge_r', 0) > 0]
    frame_velocities = [0.0] * len(param_list)
    if len(valid_indices) < 2:
        return 0.0

    # Sort valid frames by timestamp
    valid_frames = [(i, param_list[i]) for i in valid_indices]
    valid_frames.sort(key=lambda x: x[1]['timestamp'])

    # Group into continuous events (gap <= 12 hours)
    events = []
    current_event = [valid_frames[0]]
    for idx, frame in valid_frames[1:]:
        gap_sec = (frame['timestamp'] - current_event[-1][1]['timestamp']).total_seconds()
        if 0 < gap_sec <= 12 * 3600:
            current_event.append((idx, frame))
        else:
            if len(current_event) >= 2:
                events.append(current_event)
            current_event = [(idx, frame)]
    if len(current_event) >= 2:
        events.append(current_event)

    all_event_speeds = []
    for event in events:
        t0 = event[0][1]['timestamp']
        times_sec = np.array([(f[1]['timestamp'] - t0).total_seconds() for f in event])
        radii_km = np.array([f[1]['leading_edge_r'] * R_SUN_KM for f in event])
        if times_sec[-1] > times_sec[0]:
            slope, _ = np.polyfit(times_sec, radii_km, 1)
            v = max(0.0, float(round(slope, 1)))
            all_event_speeds.append(v)
            for idx, _ in event:
                frame_velocities[idx] = v

    return float(round(np.mean(all_event_speeds), 1)) if all_event_speeds else 0.0

if __name__ == "__main__":
    # Unit test with synthetic CME mask
    test_mask = np.zeros((512, 512), dtype=np.uint8)
    # Draw a CME arc in North-East quadrant (around 45 deg PA)
    cv2.ellipse(test_mask, (256, 256), (150, 150), 0, -60, 0, 1, -1)
    
    params = compute_cme_parameters(test_mask)
    print("Synthetic CME Mask Parameters:")
    for k, v in params.items():
        print(f"  {k}: {v}")
