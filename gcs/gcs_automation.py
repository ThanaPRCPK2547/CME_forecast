
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)


import json
import os

import numpy as np
import cv2
from scipy.optimize import minimize

from cme import cme_arrival
from gcs.gcs_model import GCSModel
from cme.cme_parameters import compute_cme_parameters, R_SUN_KM

# Standard 1 AU distance in kilometers
AU_KM = 149597870.7

STEREO_EPHEMERIS_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "stereo_a_ephemeris_cache.json")
_EPHEMERIS_MEMO = None


def _load_ephemeris_cache():
    global _EPHEMERIS_MEMO
    if _EPHEMERIS_MEMO is None:
        try:
            with open(STEREO_EPHEMERIS_CACHE, "r", encoding="utf-8") as f:
                _EPHEMERIS_MEMO = json.load(f)
        except (OSError, ValueError):
            _EPHEMERIS_MEMO = {}
    return _EPHEMERIS_MEMO


def _query_horizons(d_str):
    try:
        from sunpy.coordinates import get_horizons_coord, frames
        import astropy.units as u
        c = get_horizons_coord("STEREO-A", d_str).transform_to(frames.HeliographicStonyhurst(obstime=d_str))
        return float(c.lon.to(u.deg).value), float(c.lat.to(u.deg).value)
    except Exception:
        return None


def get_stereo_ephemeris(timestamp):
    if timestamp is None:
        return 161.8, 0.0
    d_str = timestamp.strftime('%Y-%m-%d')
    cache = _load_ephemeris_cache()
    if d_str in cache:
        return float(cache[d_str][0]), float(cache[d_str][1])
    result = _query_horizons(d_str)
    if result is not None:
        cache[d_str] = [round(result[0], 3), round(result[1], 3)]
        try:
            os.makedirs(os.path.dirname(STEREO_EPHEMERIS_CACHE), exist_ok=True)
            with open(STEREO_EPHEMERIS_CACHE, "w", encoding="utf-8") as f:
                json.dump(dict(sorted(cache.items())), f, indent=1)
        except OSError:
            pass
        return result

    # Offline fallback: analytical drift ~ +21.65 deg/yr since launch (2006.816); latitude ignored.
    year = timestamp.year
    day_of_year = timestamp.timetuple().tm_yday
    dec_year = year + (day_of_year - 1.0) / 365.25
    drift = (dec_year - 2006.816) * 21.65
    lon = (drift + 180.0) % 360.0 - 180.0
    return float(lon), 0.0


def triangulate_cme_apex(pa_lasco, pa_stereo, obs_lon_stereo, obs_lat_stereo=0.0, obs_lon_lasco=0.0, obs_lat_lasco=0.0):
    def get_obs_basis(lon_deg, lat_deg):
        phi = np.radians(lon_deg)
        theta = np.radians(lat_deg)
        Z = np.array([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), np.sin(theta)])
        Y = np.array([-np.sin(theta) * np.cos(phi), -np.sin(theta) * np.sin(phi), np.cos(theta)])
        X = np.cross(Y, Z)
        return X, Y, Z

    X_l, Y_l, Z_l = get_obs_basis(obs_lon_lasco, obs_lat_lasco)
    X_s, Y_s, Z_s = get_obs_basis(obs_lon_stereo, obs_lat_stereo)

    pa_l_rad = np.radians(pa_lasco)
    d_l = -np.sin(pa_l_rad) * X_l + np.cos(pa_l_rad) * Y_l

    pa_s_rad = np.radians(pa_stereo)
    d_s = -np.sin(pa_s_rad) * X_s + np.cos(pa_s_rad) * Y_s

    n_l = np.cross(d_l, Z_l)
    n_s = np.cross(d_s, Z_s)

    v = np.cross(n_l, n_s)
    norm = np.linalg.norm(v)
    if norm < 1e-4:
        return None, None
    v = v / norm

    # Disambiguate forward vs backward vector: projection onto plane of sky should match detected side
    if np.dot(v, d_l) < 0:
        v = -v

    lon = float(np.degrees(np.arctan2(v[1], v[0])))
    lat = float(np.degrees(np.arcsin(np.clip(v[2], -1.0, 1.0))))
    return lon, lat


def compute_anchored_latitude(pa_lasco, lon_deg):
    if pa_lasco is None or pa_lasco == "Halo":
        return 0.0
    pa_rad = np.radians(pa_lasco)
    sin_pa = np.sin(pa_rad)
    cos_pa = np.cos(pa_rad)

    # Near pure North/South (sin_pa -> 0)
    if abs(sin_pa) < 1e-4:
        return 70.0 if cos_pa > 0 else -70.0

    cot_pa = cos_pa / sin_pa
    lon_rad = np.radians(lon_deg)
    tan_lat = -np.sin(lon_rad) * cot_pa
    lat = np.degrees(np.arctan(tan_lat))

    # Disambiguate North vs South hemisphere by cos(pa_lasco)
    is_north = (pa_lasco < 90.0 or pa_lasco > 270.0)
    if is_north and lat < 0:
        lat = -lat
    elif not is_north and lat > 0:
        lat = -lat

    return float(np.clip(lat, -75.0, 75.0))



# Rule 11 (revised 2026-09-30): de-project the LASCO leading edge for Limb-mode height
# bounds (H <= 1.25 r_l / sin(psi), sin(psi) floored at 0.5, H <= 12 Rs) instead of capping
# H at ~1.2 r_l, which assumes a plane-of-sky CME and forced out-of-plane CMEs such as
# 2017-09-06 (W34) to a wrong longitude. CME_GCS_DEPROJECT=0 restores the old cap.
DEPROJECT_HEIGHT = os.environ.get("CME_GCS_DEPROJECT", "1") == "1"
DEPROJECT_MIN_SIN_PSI = 0.5
DEPROJECT_MAX_HEIGHT = 20.0  # STEREO COR2 sees to ~15 Rs in the plane of sky


def _sin_psi(lon_deg, lat_deg, floor, obs_lon=0.0, obs_lat=0.0):
    a = np.array([np.cos(np.radians(lat_deg)) * np.cos(np.radians(lon_deg)),
                  np.cos(np.radians(lat_deg)) * np.sin(np.radians(lon_deg)), np.sin(np.radians(lat_deg))])
    o = np.array([np.cos(np.radians(obs_lat)) * np.cos(np.radians(obs_lon)),
                  np.cos(np.radians(obs_lat)) * np.sin(np.radians(obs_lon)), np.sin(np.radians(obs_lat))])
    c = float(np.dot(a, o))
    return max(floor, float(np.sqrt(max(0.0, 1.0 - c * c))))


def _deprojected_height(lon, lat, r_l, r_s, stereo_lon, stereo_lat):
    h = r_l / _sin_psi(lon, lat, DEPROJECT_MIN_SIN_PSI)
    if r_s:
        h = max(h, r_s / _sin_psi(lon, lat, DEPROJECT_MIN_SIN_PSI, stereo_lon, stereo_lat))
    return h


# GCS fit similarity per view: Tversky index TP / (TP + a*FP + b*FN). a = b = 1 is IoU.
# b > a rewards enclosing the whole detected CME (coverage) over a tight but partial fit.
GCS_FP_WEIGHT = float(os.environ.get("CME_GCS_FP_WEIGHT", "1.0"))
GCS_FN_WEIGHT = float(os.environ.get("CME_GCS_FN_WEIGHT", "1.0"))


def mask_similarity(mask_true, mask_pred, fp_weight=None, fn_weight=None):
    a = GCS_FP_WEIGHT if fp_weight is None else fp_weight
    b = GCS_FN_WEIGHT if fn_weight is None else fn_weight
    t, p = mask_true > 0, mask_pred > 0
    tp = float(np.logical_and(t, p).sum())
    fp = float(np.logical_and(~t, p).sum())
    fn = float(np.logical_and(t, ~p).sum())
    denom = tp + a * fp + b * fn
    return 1.0 if denom == 0 else tp / denom


# Halo-mode apex height cap: COR2 sees ~15 Rs in the plane of sky; the former 32 Rs cap let the
# envelope inflate far beyond both fields of view.
HALO_MAX_HEIGHT = 20.0
# Second, wider optimizer pass for Limb fits (see GCSAutomation.fit). CME_GCS_REFINE=0 disables it.
# Temporal benchmark (19 fits): mean IoU 0.554 -> 0.570, known-source lon error 8.1 -> 7.7 deg,
# no fit worse by more than 0.002; about +7 s per fit.
GCS_REFINE = os.environ.get("CME_GCS_REFINE", "1") == "1"
GCS_REFINE_MAX_ITER = 60


def projected_pa(lon_deg, lat_deg, obs_lon=0.0):
    x_pos = np.cos(np.radians(lat_deg)) * np.sin(np.radians(lon_deg - obs_lon))
    y_pos = np.sin(np.radians(lat_deg))
    return float((np.degrees(np.arctan2(-x_pos, y_pos)) + 360.0) % 360.0)


def filter_small_components(mask, min_size=100):
    if mask.sum() == 0:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    clean = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            clean[labels == i] = 1
    if clean.sum() == 0 and num_labels > 1:
        # Fallback to largest non-background component if all are below min_size
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_label = 1 + int(np.argmax(areas))
        clean[labels == largest_label] = 1
    return clean


def get_top_components(mask, n=2, min_size=150):
    if mask.sum() == 0:
        return [mask]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    components = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_size:
            components.append((i, area))
    components.sort(key=lambda x: x[1], reverse=True)
    
    top_masks = []
    for comp in components[:n]:
        c_mask = np.zeros_like(mask, dtype=np.uint8)
        c_mask[labels == comp[0]] = 1
        top_masks.append(c_mask)
        
    return top_masks if len(top_masks) > 0 else [mask]

# Rule 20 acceptance thresholds (see disambiguate_masks_via_epipolar_geometry).
R20_MAX_PA_ERR = 20.0        # deg: triangulated apex must project onto each blob's PA
R20_MAX_HEIGHT_MISMATCH = 0.5  # relative disagreement of the two de-projected heights
R20_MIN_SIN_PSI = 0.3        # skip views looking almost along the apex direction
R20_MAX_ERASE_FRACTION = 0.5  # only erase blobs smaller than this fraction of the kept blob;
                              # larger ones are usually fragments of a wide CME, not streamers


def disambiguate_masks_via_epipolar_geometry(m_s, m_l, r_sun_stereo, r_sun_lasco, obs_lon_stereo, obs_lat_stereo=0.0):
    if np.sum(m_s) == 0 and np.sum(m_l) == 0:
        return m_s, m_l
    if np.sum(m_s) == 0 or np.sum(m_l) == 0:
        # Single view: no triangulation possible; drop only small blobs next to a dominant one.
        def _largest_only(mask):
            if mask.sum() == 0:
                return mask
            n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
            areas = stats[1:, cv2.CC_STAT_AREA]
            keep = np.zeros_like(mask)
            for i, area in enumerate(areas, start=1):
                if area >= R20_MAX_ERASE_FRACTION * areas.max():
                    keep[labels == i] = 1
            return keep.astype(mask.dtype)
        return _largest_only(m_s), _largest_only(m_l)
    s_blobs = get_top_components(m_s, n=2, min_size=150)
    l_blobs = get_top_components(m_l, n=2, min_size=150)
    if len(s_blobs) == 1 and len(l_blobs) == 1:
        return m_s, m_l

    def _pa_err(a, b):
        return abs(((a - b) + 180.0) % 360.0 - 180.0)

    def _sin_psi(lon, lat, obs_lon, obs_lat):
        a = np.array([np.cos(np.radians(lat)) * np.cos(np.radians(lon)),
                      np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))])
        o = np.array([np.cos(np.radians(obs_lat)) * np.cos(np.radians(obs_lon)),
                      np.cos(np.radians(obs_lat)) * np.sin(np.radians(obs_lon)), np.sin(np.radians(obs_lat))])
        return float(np.sqrt(max(0.0, 1.0 - float(np.dot(a, o)) ** 2)))

    best = None
    for sb in s_blobs:
        p_s = compute_cme_parameters(sb, center=(256.0, 256.0), r_sun_pixels=r_sun_stereo)
        pa_s = p_s.get('central_pa')
        if pa_s is None or pa_s == "Halo":
            continue
        for lb in l_blobs:
            p_l = compute_cme_parameters(lb, center=(256.0, 256.0), r_sun_pixels=r_sun_lasco)
            pa_l = p_l.get('central_pa')
            if pa_l is None or pa_l == "Halo":
                continue
            lon, lat = triangulate_cme_apex(pa_l, pa_s, obs_lon_stereo, obs_lat_stereo=obs_lat_stereo)
            if lon is None:
                continue
            if (_pa_err(projected_pa(lon, lat, 0.0), pa_l) > R20_MAX_PA_ERR or
                    _pa_err(projected_pa(lon, lat, obs_lon_stereo), pa_s) > R20_MAX_PA_ERR):
                continue
            sin_l = _sin_psi(lon, lat, 0.0, 0.0)
            sin_s = _sin_psi(lon, lat, obs_lon_stereo, obs_lat_stereo)
            if min(sin_l, sin_s) < R20_MIN_SIN_PSI:
                continue
            h_l = p_l.get('leading_edge_r', 0.0) / sin_l
            h_s = p_s.get('leading_edge_r', 0.0) / sin_s
            mismatch = abs(h_l - h_s) / max(h_l, h_s, 1e-6)
            if mismatch > R20_MAX_HEIGHT_MISMATCH:
                continue
            key = (round(mismatch, 2), -(int(sb.sum()) + int(lb.sum())))
            if best is None or key < best[0]:
                best = (key, sb, lb)

    if best is None:
        return m_s, m_l

    def _prune(mask, keep):
        out = keep.copy()
        n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
        keep_area = int(keep.sum())
        for i in range(1, n):
            comp = labels == i
            if not (comp & (keep > 0)).any() and stats[i, cv2.CC_STAT_AREA] >= R20_MAX_ERASE_FRACTION * keep_area:
                out[comp] = 1
        return out.astype(mask.dtype)

    return _prune(m_s, best[1]), _prune(m_l, best[2])


class GCSAutomation:
    def __init__(self, stereo_lon=161.8, stereo_lat=0.0, lasco_lon=0.0, lasco_lat=0.0):
        self.stereo_lon = stereo_lon
        self.stereo_lat = stereo_lat
        self.lasco_lon = lasco_lon
        self.lasco_lat = lasco_lat
        self.gcs = GCSModel()

    def update_ephemeris(self, timestamp):
        lon, lat = get_stereo_ephemeris(timestamp)
        self.stereo_lon = lon
        self.stereo_lat = lat

    def split_dual_view(self, image_or_mask):
        h, w = image_or_mask.shape[:2]
        mid_x = w // 2
        left_panel = image_or_mask[:, :mid_x]
        right_panel = image_or_mask[:, mid_x:]
        return left_panel, right_panel

    def calculate_mask_iou(self, mask_true, mask_pred):
        intersection = np.logical_and(mask_true > 0, mask_pred > 0).sum()
        union = np.logical_or(mask_true > 0, mask_pred > 0).sum()
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        return float(intersection) / float(union)

    def estimate_initial_parameters(self, left_mask, right_mask, r_sun_stereo=17.07, r_sun_lasco=40.0, obs_time=None, force_halo=False):
        if obs_time is not None:
            self.update_ephemeris(obs_time)

        # Un-squeeze to 512x512 square if masks are squeezed 256x512 halves
        h_l, w_l = left_mask.shape
        h_r, w_r = right_mask.shape
        m_s = cv2.resize((left_mask > 0).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) if w_l != 512 else (left_mask > 0).astype(np.uint8)
        m_l = cv2.resize((right_mask > 0).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) if w_r != 512 else (right_mask > 0).astype(np.uint8)

        p_stereo = compute_cme_parameters(m_s, center=(256.0, 256.0), r_sun_pixels=r_sun_stereo)
        p_lasco = compute_cme_parameters(m_l, center=(256.0, 256.0), r_sun_pixels=r_sun_lasco)

        aw_s = p_stereo.get('angular_width', 50.0)
        aw_l = p_lasco.get('angular_width', 50.0)
        r_s = max(2.5, p_stereo.get('leading_edge_r', 4.0))
        r_l = max(2.0, p_lasco.get('leading_edge_r', 4.0))
        pa_lasco = p_lasco.get('central_pa')
        pa_stereo = p_stereo.get('central_pa')

        # Check East-West bilateral expansion in LASCO C2
        y_l, x_l = np.where(m_l == 1)
        if len(x_l) > 0:
            east_l = int((x_l < 256).sum())
            west_l = int((x_l >= 256).sum())
            min_side_l = min(east_l, west_l)
            max_side_l = max(east_l, west_l)
            bilateral_ratio = min_side_l / (max_side_l + 1e-5)
            # Bilateral Halo requires substantial symmetric expansion across both solar limbs (quadrant_count >= 4)
            is_bilateral_halo = bool(min_side_l >= 8000 and bilateral_ratio >= 0.50 and p_lasco.get('quadrant_count', 0) >= 4)
        else:
            is_bilateral_halo = False

        # Strict 2-Stage Auto-Classifier:
        # Full Halo is triggered when:
        # 1. User explicitly set force_halo=True, OR
        # 2. LASCO C2 exhibits halo characteristics (central_pa == 'Halo', is_full_halo, AW >= 265° with >= 3 quads, 4 quads with AW >= 260°, or bilateral expansion), OR
        # 3. STEREO COR2 exhibits halo characteristics (central_pa == 'Halo', is_full_halo, AW >= 270° with >= 3 quads, or 4 quads with AW >= 240°).
        # Broad limb CMEs (AW 90° - 260°) on a single flank (quadrants <= 2) MUST NEVER trigger Full Halo!
        halo_in_lasco = bool(
            pa_lasco == "Halo" or 
            p_lasco.get('is_full_halo', False) or 
            p_lasco.get('is_halo', False) or
            (p_lasco.get('angular_width', 0.0) >= 265.0 and p_lasco.get('quadrant_count', 0) >= 3) or
            (p_lasco.get('quadrant_count', 0) >= 4 and p_lasco.get('angular_width', 0.0) >= 260.0) or
            is_bilateral_halo
        )
        # Massive global halo in STEREO (Rule 7: >=20,000 px across all 4 quadrants with AW >= 240°)
        halo_in_stereo = bool(
            (p_stereo.get('cme_pixel_count', 0) >= 20000 and 
             p_stereo.get('leading_edge_r', 0) >= 6.0 and 
             p_stereo.get('quadrant_count', 0) >= 4 and
             p_stereo.get('angular_width', 0.0) >= 240.0)
        )
        # SOHO LASCO C2 is primary authority along Sun-Earth line. Global halo in STEREO triggers halo if LASCO also shows multi-quadrant coverage
        if p_lasco.get('cme_pixel_count', 0) == 0:
            # Rule 7: only SOHO LASCO C2 may trigger Full Halo mode; STEREO never does.
            is_halo_mode = bool(force_halo)
        else:
            # Rule 7: LASCO C2 authority only. STEREO sees Earth-directed CMEs near its limb, and a
            # wide STEREO mask (e.g. 2014-07-22, STEREO AW 360 deg vs LASCO 96 deg) must not force a halo fit.
            is_halo_mode = bool(force_halo or halo_in_lasco)

        # STEREO-only detection (LASCO mask empty: data gap, CME not yet in C2 FOV, or missed).
        # Rule 11/16 anchor the apex to the LASCO PA and hemisphere; with no LASCO detection
        # there is no LASCO PA, and substituting the STEREO PA applies STEREO-frame angles in
        # the Earth frame, which puts the wireframe on the wrong side whenever STEREO-A is far
        # from Earth. Anchor to the STEREO PA in the STEREO plane of sky instead.
        stereo_pa = p_stereo.get('central_pa')
        if (not is_halo_mode and p_lasco.get('cme_pixel_count', 0) == 0
                and p_stereo.get('cme_pixel_count', 0) > 0 and stereo_pa not in (None, "Halo")):
            half_angle_init = float(np.clip(aw_s * 0.35, 18.0, 38.0))
            aspect_ratio_init = 0.28
            h_init = float(np.clip(r_s * 1.05, 2.5, 20.0))
            best = (-1.0, self.stereo_lon, 0.0, 0.0)
            test_model = GCSModel()
            for cand_lon in np.arange(-180.0, 180.0, 10.0):
                cand_lat = compute_anchored_latitude(stereo_pa, cand_lon - self.stereo_lon)
                for cand_tilt in (-20.0, 0.0, 20.0):
                    test_model.set_parameters(cand_lon, cand_lat, cand_tilt, half_angle_init, aspect_ratio_init, h_init)
                    ms = test_model.generate_synthetic_mask((512, 512), obs_lon=self.stereo_lon, obs_lat=self.stereo_lat,
                                                            center=(256.0, 256.0), r_sun_pixels=r_sun_stereo)
                    score = mask_similarity(m_s, ms)
                    if score > best[0]:
                        best = (score, float(cand_lon), float(cand_lat), float(cand_tilt))
            return {
                'lon': best[1], 'lat': best[2], 'tilt': best[3],
                'half_angle': half_angle_init, 'aspect_ratio': aspect_ratio_init, 'height': h_init,
                'is_halo_mode': False, 'stereo_only': True, 'pa_target': stereo_pa,
                'p_stereo_2d': p_stereo, 'p_lasco_2d': p_lasco,
            }

        if is_halo_mode:
            # Full Halo / Earth-directed Prior with Leading-Edge Envelope Sizing:
            # Symmetrically expanding cone along Earth line-of-sight (lon ~ 0°, lat ~ 0°)
            # Align initial apex direction with 2D PA if asymmetric halo
            if pa_lasco is not None and pa_lasco != "Halo":
                lat_init = float(np.clip(90.0 - pa_lasco if pa_lasco <= 180.0 else pa_lasco - 270.0, -25.0, 25.0))
                tilt_init = float(np.clip((pa_lasco - 90.0) * 0.3, -30.0, 30.0))
            else:
                lat_init = 0.0
                tilt_init = 0.0
            half_angle_init = 65.0
            aspect_ratio_init = 0.45
            
            # Leading-Edge Envelope formula:
            # Enforce H_apex such that projected shell spans the 360° outer radius R_max in LASCO C2
            alpha_rad = np.radians(half_angle_init)
            denom = np.sin(alpha_rad) + aspect_ratio_init * np.cos(alpha_rad)
            r_max_lasco = max(4.0, r_l)
            h_envelope = (r_max_lasco / max(denom, 0.5)) * 1.15
            h_init = float(np.clip(max(h_envelope, r_s * 1.25), 8.0, 28.0))
            
            candidate_longitudes = [-25.0, -15.0, 0.0, 15.0, 25.0]
            if m_s.sum() > 0:
                # A LASCO halo can be front-sided (towards Earth) or back-sided (away from Earth,
                # e.g. the 2012-07-23 far-side CME). Only STEREO can tell them apart, so let the
                # dual-view grid score both families instead of assuming an Earth-directed cone.
                candidate_longitudes += [155.0, 165.0, 180.0, 195.0, 205.0]
            h_init = float(min(h_init, HALO_MAX_HEIGHT))
            candidate_tilts = [-20.0, 0.0, 20.0]
        else:
            # 1. 2D Position Angles to Stonyhurst Latitude (theta) for Limb CMEs
            if pa_lasco is None or pa_lasco == "Halo":
                pa_lasco = pa_stereo if (pa_stereo is not None and pa_stereo != "Halo") else 90.0
            if pa_stereo is None or pa_stereo == "Halo":
                pa_stereo = pa_lasco

            is_west = (180.0 <= pa_lasco < 360.0) if pa_lasco is not None else True
            is_north = (pa_lasco < 90.0 or pa_lasco > 270.0) if pa_lasco is not None else True

            # Try Closed-Form Epipolar Stereoscopic Triangulation when both views detect CME
            tri_lon, tri_lat = None, None
            if pa_lasco is not None and pa_stereo is not None and pa_lasco != "Halo" and pa_stereo != "Halo":
                t_lon, t_lat = triangulate_cme_apex(
                    pa_lasco, pa_stereo,
                    obs_lon_stereo=self.stereo_lon, obs_lat_stereo=self.stereo_lat,
                    obs_lon_lasco=self.lasco_lon, obs_lat_lasco=self.lasco_lat
                )
                if t_lon is not None and t_lat is not None and not np.isnan(t_lon) and not np.isnan(t_lat):
                    # Disambiguate East/West and North/South
                    t_lon = abs(t_lon) if is_west else -abs(t_lon)
                    t_lat = abs(t_lat) if is_north else -abs(t_lat)
                    # Rule 16: Guard against degenerate triangulation by verifying LASCO POS PA
                    p_pos_tri = np.array([np.cos(np.radians(t_lat)) * np.sin(np.radians(t_lon)), np.sin(np.radians(t_lat))])
                    norm_tri = np.linalg.norm(p_pos_tri) + 1e-6
                    tri_proj_pa = (np.degrees(np.arctan2(-p_pos_tri[0] / norm_tri, p_pos_tri[1] / norm_tri)) + 360.0) % 360.0
                    ang_err = min(abs(tri_proj_pa - pa_lasco), 360.0 - abs(tri_proj_pa - pa_lasco))
                    if ang_err <= 15.0:
                        tri_lon, tri_lat = t_lon, t_lat

            # Rule 16: Candidate longitudes spanning full limb geometry
            if tri_lon is not None:
                cand_center = float(np.clip(tri_lon, -105.0, 105.0))
                candidate_longitudes = [cand_center - 15.0, cand_center - 7.5, cand_center, cand_center + 7.5, cand_center + 15.0]
            elif is_west:
                candidate_longitudes = [30.0, 45.0, 60.0, 75.0, 90.0, 105.0]
            else:
                candidate_longitudes = [-105.0, -90.0, -75.0, -60.0, -45.0, -30.0]
            candidate_tilts = [-20.0, -10.0, 0.0, 10.0, 20.0]

            # Initial default coordinates anchored directly via closed-form geometry
            default_lon = float(candidate_longitudes[len(candidate_longitudes) // 2])
            lat_init = compute_anchored_latitude(pa_lasco, default_lon)
            tilt_init = float(np.clip((pa_lasco - 90.0) * 0.3, -40.0, 40.0))

            # 2. Leading Edge 3D Height (de-projected)
            is_lasco_cme = (p_lasco.get('cme_pixel_count', 0) >= 500 and r_l <= 6.2)
            if DEPROJECT_HEIGHT and is_lasco_cme:
                r_s_obs = p_stereo.get('leading_edge_r', 0.0) if p_stereo.get('cme_pixel_count', 0) > 0 else 0.0
                h_init = float(np.clip(_deprojected_height(default_lon, lat_init, r_l, r_s_obs, self.stereo_lon, self.stereo_lat) * 1.05,
                                       2.5, DEPROJECT_MAX_HEIGHT))
            else:
                sin_psi_l = max(0.65, np.sqrt(max(0.0, 1.0 - (np.cos(np.radians(lat_init)) * np.cos(np.radians(default_lon)))**2)))
                h_init = float(np.clip((r_l / sin_psi_l) * 1.05 if is_lasco_cme else max(r_s, r_l) * 1.05, 2.5, 6.2 if is_lasco_cme else 20.0))

            # 3. Half-Angle (alpha) & Aspect Ratio (kappa)
            eff_aw = p_lasco.get('angular_width', 50.0) if p_lasco.get('angular_width', 0.0) <= 120.0 else min(aw_s, aw_l)
            half_angle_init = float(np.clip(eff_aw * 0.35, 18.0, 38.0))
            aspect_ratio_init = 0.28

        # 5. Fast grid search for initial (lon, lat, tilt) across candidate angles
        best_lon = default_lon if not is_halo_mode else 0.0
        best_lat = lat_init
        best_tilt = tilt_init
        best_score = -1.0

        if m_s.sum() > 0 or m_l.sum() > 0:
            test_model = GCSModel()
            for cand_tilt in candidate_tilts:
                for cand_lon in candidate_longitudes:
                    cand_lat = lat_init if is_halo_mode else compute_anchored_latitude(pa_lasco, cand_lon)
                    test_model.set_parameters(cand_lon, cand_lat, cand_tilt, half_angle_init, aspect_ratio_init, h_init)
                    ms = test_model.generate_synthetic_mask((512, 512), obs_lon=self.stereo_lon, obs_lat=self.stereo_lat,
                                                            center=(256.0, 256.0), r_sun_pixels=r_sun_stereo)
                    ml = test_model.generate_synthetic_mask((512, 512), obs_lon=self.lasco_lon, obs_lat=self.lasco_lat,
                                                            center=(256.0, 256.0), r_sun_pixels=r_sun_lasco)
                    iou_s = mask_similarity(m_s, ms)
                    iou_l = mask_similarity(m_l, ml)
                    if m_s.sum() > 0 and m_l.sum() > 0:
                        score = (2.0 * iou_s * iou_l) / (iou_s + iou_l + 1e-4) + 0.25 * (iou_s + iou_l)
                    elif m_l.sum() > 0:
                        score = iou_l
                    else:
                        score = iou_s

                    if score > best_score:
                        best_score = score
                        best_lon = cand_lon
                        best_lat = cand_lat
                        best_tilt = cand_tilt
            lon_init = best_lon
            lat_init = best_lat
            tilt_init = best_tilt
        else:
            lon_init = default_lon if not is_halo_mode else 0.0
            lat_init = compute_anchored_latitude(pa_lasco, lon_init) if not is_halo_mode else 0.0

        initial_params = {
            'lon': lon_init,
            'lat': lat_init,
            'tilt': tilt_init,
            'half_angle': half_angle_init,
            'aspect_ratio': aspect_ratio_init,
            'height': h_init,
            'is_halo_mode': is_halo_mode,
            'p_stereo_2d': p_stereo,
            'p_lasco_2d': p_lasco
        }
        return initial_params

    def fit(self, left_cme_mask, right_cme_mask, r_sun_stereo=17.07, r_sun_lasco=40.0, r_sun_pixels=None, max_iter=30, obs_time=None, force_halo=False):
        if obs_time is not None:
            self.update_ephemeris(obs_time)

        # Allow single r_sun_pixels for backwards compatibility
        if r_sun_pixels is not None:
            r_sun_stereo = r_sun_pixels
            r_sun_lasco = r_sun_pixels

        # Fast exit if both masks are empty
        if left_cme_mask.sum() == 0 and right_cme_mask.sum() == 0:
            return {
                'lon': 0.0, 'lat': 0.0, 'tilt': 0.0, 'half_angle': 25.0,
                'aspect_ratio': 0.25, 'height': 0.0, 'iou_stereo': 0.0,
                'iou_lasco': 0.0, 'mean_iou': 0.0, 'status': 'empty_mask',
                'is_halo_mode': bool(force_halo)
            }

        # Un-squeeze to 512x512 square if masks are 256x512 halves
        h_s_in, w_s_in = left_cme_mask.shape
        h_l_in, w_l_in = right_cme_mask.shape
        target_s = cv2.resize((left_cme_mask > 0).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) if w_s_in != 512 else (left_cme_mask > 0).astype(np.uint8)
        target_l = cv2.resize((right_cme_mask > 0).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) if w_l_in != 512 else (right_cme_mask > 0).astype(np.uint8)

        # Denoise target masks for robust fitting and initialization (<100 px)
        target_s = filter_small_components(target_s, min_size=100)
        target_l = filter_small_components(target_l, min_size=100)

        # 1. Analytical Initialization with 2-Stage Auto-Classifier
        init = self.estimate_initial_parameters(
            target_s, target_l,
            r_sun_stereo=r_sun_stereo, r_sun_lasco=r_sun_lasco,
            obs_time=obs_time, force_halo=force_halo
        )
        center = (256.0, 256.0)
        is_halo_mode = init.get('is_halo_mode', False) or force_halo

        # Parameter vector: [lon, lat, tilt, half_angle, aspect_ratio, height]
        p0 = np.array([
            init['lon'], init['lat'], init['tilt'],
            init['half_angle'], init['aspect_ratio'], init['height']
        ])

        # Bounds: [min, max] adapted for Full Halo vs standard limb CMEs
        stereo_only = init.get('stereo_only', False)
        if stereo_only:
            pa_s = init['pa_target']
            r_s = init.get('p_stereo_2d', {}).get('leading_edge_r', 4.0)
            lon_min, lon_max = init['lon'] - 25.0, init['lon'] + 25.0
            lat_ends = [compute_anchored_latitude(pa_s, lon_min - self.stereo_lon),
                        compute_anchored_latitude(pa_s, lon_max - self.stereo_lon), init['lat']]
            bounds = [
                (lon_min, lon_max),
                (max(-75.0, min(lat_ends) - 4.0), min(75.0, max(lat_ends) + 4.0)),
                (-45.0, 45.0),
                (max(12.0, init['half_angle'] * 0.75), min(48.0, max(init['half_angle'] * 1.30, 36.0))),
                (0.18, 0.40),
                (max(2.5, r_s * 0.8), min(20.0, max(3.5, r_s * 1.5))),
            ]
        elif is_halo_mode:
            lon_c = init['lon'] if abs(((init['lon'] + 180.0) % 360.0) - 180.0) > 90.0 else 0.0
            bounds = [
                (lon_c - 30.0, lon_c + 30.0),  # lon: front (Earth) or back-sided cone, chosen by the grid
                (-25.0, 25.0),     # lat: solar disk origin
                (-60.0, 60.0),     # tilt
                (50.0, 85.0),      # half_angle: wide cone for Full Halo
                (0.35, 0.65),      # aspect_ratio: inflated bubble
                (max(6.0, init['height'] * 0.8), min(HALO_MAX_HEIGHT, max(init['height'] * 1.5, 7.0)))  # height
            ]
        else:
            pa_target = init.get('p_lasco_2d', {}).get('central_pa')
            p_lasco = init.get('p_lasco_2d', {})
            r_l = p_lasco.get('leading_edge_r', 4.0)
            aw_l = p_lasco.get('angular_width', 50.0)
            is_lasco_cme = (p_lasco.get('cme_pixel_count', 0) >= 500 and r_l <= 6.2)

            lon_min = max(-135.0, init['lon'] - 20.0)
            lon_max = min(135.0, init['lon'] + 20.0)
            
            # Anchor lat bounds strictly to the curve defined by the PA trajectory across lon range
            lat_bound_1 = compute_anchored_latitude(pa_target, lon_min) if (pa_target and pa_target != "Halo") else init['lat']
            lat_bound_2 = compute_anchored_latitude(pa_target, lon_max) if (pa_target and pa_target != "Halo") else init['lat']
            lat_min = max(-75.0, min(lat_bound_1, lat_bound_2, init['lat']) - 4.0)
            lat_max = min(75.0, max(lat_bound_1, lat_bound_2, init['lat']) + 4.0)
            
            # Sizing: dynamic tight envelope wrapping (Rule 16)
            if DEPROJECT_HEIGHT and is_lasco_cme:
                p_st = init.get('p_stereo_2d', {})
                r_s_obs = p_st.get('leading_edge_r', 0.0) if p_st.get('cme_pixel_count', 0) > 0 else 0.0
                h_upper = min(DEPROJECT_MAX_HEIGHT, max(3.5, 1.25 * _deprojected_height(
                    init['lon'], init['lat'], r_l, r_s_obs, self.stereo_lon, self.stereo_lat)))
            else:
                h_upper = min(6.4, max(3.5, r_l * 1.18)) if is_lasco_cme else min(26.0, init['height'] * 1.25)
            h_lower = max(2.2, min(init['height'] * 0.85, r_l * 0.82)) if is_lasco_cme else max(2.5, init['height'] * 0.80)
            ha_min = max(12.0, min(init['half_angle'] * 0.75, 20.0))
            ha_max = min(48.0, max(init['half_angle'] * 1.30, 36.0))

            bounds = [
                (lon_min, lon_max),   # lon: anchored around detected CME limb
                (lat_min, lat_max),   # lat: tightly bounded to PA-anchored latitude
                (-45.0, 45.0),        # tilt: physically bounded to solar magnetic neutral line
                (ha_min, ha_max),     # half_angle: tight envelope around detected AW
                (0.18, 0.40),         # aspect_ratio: flux rope cross-section (0.18 - 0.40)
                (h_lower, h_upper)    # height strictly anchored to LASCO leading edge
            ]

        # Ensure initial guess strictly conforms to bounds
        p0 = np.clip(p0, [b[0] for b in bounds], [b[1] for b in bounds])

        model = GCSModel()
        best_p = [np.copy(p0)]
        best_loss = [float('inf')]

        pa_target = init['pa_target'] if stereo_only else init.get('p_lasco_2d', {}).get('central_pa')
        pa_obs_lon = self.stereo_lon if stereo_only else self.lasco_lon

        # 2. Objective Function: Dual-View Smooth Harmonic IoU Loss with instrument scales
        def loss_fn(p):
            lon, lat, tilt, half_angle, aspect_ratio, height = p
            model.set_parameters(lon, lat, tilt, half_angle, aspect_ratio, height)

            # Generate synthetic masks using instrument-specific pixel calibrations
            mask_s = model.generate_synthetic_mask(
                img_shape=(512, 512), obs_lon=self.stereo_lon, obs_lat=self.stereo_lat,
                center=center, r_sun_pixels=r_sun_stereo
            )
            mask_l = model.generate_synthetic_mask(
                img_shape=(512, 512), obs_lon=self.lasco_lon, obs_lat=self.lasco_lat,
                center=center, r_sun_pixels=r_sun_lasco
            )

            iou_s = mask_similarity(target_s, mask_s)
            iou_l = mask_similarity(target_l, mask_l)

            # Smooth Harmonic Mean Loss prevents cliff edges and forces balanced dual-view fitting
            if target_s.sum() > 0 and target_l.sum() > 0:
                smooth_score = (2.0 * iou_s * iou_l) / (iou_s + iou_l + 0.05) + 0.25 * (iou_s + iou_l)
                loss = 1.0 - smooth_score
            elif target_s.sum() > 0:
                loss = 1.0 - iou_s
            else:
                loss = 1.0 - iou_l

            # Rule 16: Zero-Error Position Angle Alignment Penalty
            if pa_target is not None and pa_target != "Halo" and not is_halo_mode:
                proj_pa = projected_pa(lon, lat, obs_lon=pa_obs_lon)
                ang_diff_deg = min(abs(proj_pa - pa_target), 360.0 - abs(proj_pa - pa_target))
                ang_diff_rad = np.radians(ang_diff_deg)
                # Strong harmonic penalty preventing apex from deviating from detected CME core
                loss = loss + 3.0 * (1.0 - np.cos(ang_diff_rad)) + 0.05 * (ang_diff_deg / 10.0)**2

            if loss < best_loss[0]:
                best_loss[0] = loss
                best_p[0] = np.copy(p)
            return loss

        # 3. Run SciPy Powell Optimizer (gradient-free, robust for geometry)
        res = minimize(
            loss_fn, p0, method='Powell',
            bounds=bounds,
            options={'maxiter': max_iter, 'disp': False, 'xtol': 1e-2, 'ftol': 1e-2}
        )

        opt_p = best_p[0] if best_loss[0] < res.fun else res.x

        # Refinement (Limb mode): the first pass searches only lon +-20 deg and a +-4 deg band
        # around the PA-anchored latitude curve, which can leave the shell beside the mask.
        # A second pass from the best point uses the Rule 10 limits (lon +-45, lat +-30, tilt +-45),
        # Rule 6 half-angle cap (50 deg) and keeps the Rule 11 hemisphere signs and the Rule 16
        # PA penalty. best_p only ever decreases, so the result is never worse than pass one.
        if GCS_REFINE and not is_halo_mode and not stereo_only:
            pa_ok = pa_target is not None and pa_target != "Halo"
            west = (180.0 <= pa_target < 360.0) if pa_ok else None
            north = (pa_target < 90.0 or pa_target > 270.0) if pa_ok else None
            lo_lon, hi_lon = opt_p[0] - 45.0, opt_p[0] + 45.0
            lo_lat, hi_lat = max(-75.0, opt_p[1] - 30.0), min(75.0, opt_p[1] + 30.0)
            if west is not None:
                lo_lon, hi_lon = (max(lo_lon, 1.0), min(hi_lon, 160.0)) if west else (max(lo_lon, -120.0), min(hi_lon, -1.0))
                lo_lat, hi_lat = (max(lo_lat, 0.5), hi_lat) if north else (lo_lat, min(hi_lat, -0.5))
            ref_bounds = [(lo_lon, max(hi_lon, lo_lon + 1.0)), (lo_lat, max(hi_lat, lo_lat + 1.0)), (-45.0, 45.0),
                          (10.0, 50.0), (0.15, 0.60), bounds[5]]
            p_start = np.clip(best_p[0], [b[0] for b in ref_bounds], [b[1] for b in ref_bounds])
            minimize(loss_fn, p_start, method='Powell', bounds=ref_bounds,
                     options={'maxiter': GCS_REFINE_MAX_ITER, 'disp': False, 'xtol': 1e-2, 'ftol': 1e-3})
            opt_p = best_p[0]
        model.set_parameters(*opt_p)

        # Compute final IoUs
        mask_s_final = model.generate_synthetic_mask((512, 512), self.stereo_lon, self.stereo_lat, center, r_sun_stereo)
        mask_l_final = model.generate_synthetic_mask((512, 512), self.lasco_lon, self.lasco_lat, center, r_sun_lasco)
        final_iou_s = self.calculate_mask_iou(target_s, mask_s_final)
        final_iou_l = self.calculate_mask_iou(target_l, mask_l_final)
        # Coverage: fraction of the detected CME enclosed by the fitted shell.
        cov_s = mask_similarity(target_s, mask_s_final, fp_weight=0.0, fn_weight=1.0) if target_s.sum() else None
        cov_l = mask_similarity(target_l, mask_l_final, fp_weight=0.0, fn_weight=1.0) if target_l.sum() else None

        return {
            'lon': float(round((opt_p[0] + 180.0) % 360.0 - 180.0, 1)),
            'lat': float(round(opt_p[1], 1)),
            'tilt': float(round(opt_p[2], 1)),
            'half_angle': float(round(opt_p[3], 1)),
            'aspect_ratio': float(round(opt_p[4], 2)),
            'height': float(round(opt_p[5], 2)),
            'iou_stereo': float(round(final_iou_s, 3)),
            'iou_lasco': float(round(final_iou_l, 3)),
            # Average over the views that have a detection: an empty view is not a fit failure
            # (half of the unseen-CDAW fits had no STEREO mask and read as mean IoU <= 0.5 x LASCO).
            'mean_iou': float(round(np.mean([v for v, t in ((final_iou_s, target_s), (final_iou_l, target_l)) if t.sum() > 0]), 3)),
            'coverage_stereo': None if cov_s is None else float(round(cov_s, 3)),
            'coverage_lasco': None if cov_l is None else float(round(cov_l, 3)),
            'status': 'converged' if res.success else 'max_iter',
            'is_halo_mode': is_halo_mode,
            'fit_view': 'stereo_only' if stereo_only else 'dual'
        }

    def assess_earth_hazard(self, gcs_params):
        if gcs_params.get('status') == 'empty_mask' or gcs_params.get('height', 0.0) <= 0.0:
            # No CME detected in either view: nothing to assess (previously the default
            # lon=lat=0 of an empty fit was reported as a High, Earth-directed hazard).
            return {'is_earth_directed': False, 'earth_separation_deg': None,
                    'cme_angular_envelope_deg': None, 'hazard_level': 'None (No CME detected)'}
        lon = gcs_params['lon']
        lat = gcs_params['lat']
        half_angle = gcs_params['half_angle']
        aspect_ratio = gcs_params['aspect_ratio']

        # Angular separation between CME apex and Sun-Earth vector (0, 0)
        phi_rad = np.radians(lon)
        theta_rad = np.radians(lat)
        cos_sep = np.cos(theta_rad) * np.cos(phi_rad)
        sep_deg = np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0)))

        # Effective angular radius of the CME envelope
        cme_angular_radius = half_angle + np.degrees(np.arcsin(np.clip(aspect_ratio, 0.05, 0.9)))

        # Earth impact condition: separation <= envelope radius
        is_earth_directed = sep_deg <= cme_angular_radius
        impact_angle_deg = float(round(sep_deg, 1))

        # Risk level categorization
        if not is_earth_directed:
            hazard_level = ("None (Back-sided, away from Earth)" if sep_deg > 120.0
                            else "None (Deflected / Limb)")
        elif sep_deg <= 15.0:
            hazard_level = "High (Direct Flank / Frontal)"
        else:
            hazard_level = "Moderate (Glancing Blow)"

        return {
            'is_earth_directed': bool(is_earth_directed),
            'earth_separation_deg': impact_angle_deg,
            'cme_angular_envelope_deg': float(round(cme_angular_radius, 1)),
            'hazard_level': hazard_level
        }

    def calculate_3d_velocity(self, gcs_param_list):
        valid_indices = [i for i, p in enumerate(gcs_param_list) if p.get('timestamp') and p.get('height', 0) > 1.5]
        if len(valid_indices) < 2:
            return 0.0

        valid_frames = [(i, gcs_param_list[i]) for i in valid_indices]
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

        all_speeds = []
        for event in events:
            t0 = event[0][1]['timestamp']
            times_sec = np.array([(f[1]['timestamp'] - t0).total_seconds() for f in event])
            heights_km = np.array([f[1]['height'] * R_SUN_KM for f in event])
            if times_sec[-1] > times_sec[0]:
                slope, _ = np.polyfit(times_sec, heights_km, 1)
                v_3d = max(0.0, float(round(slope, 1)))
                all_speeds.append(v_3d)

        return float(round(np.mean(all_speeds), 1)) if all_speeds else 0.0

    def estimate_arrival_time_hours(self, velocity_3d_kms, current_height_rsun):
        # Drag-based model (cme_arrival.py). Its parameters were fitted with plane-of-sky CDAW
        # speeds, so a de-projected 3D speed gives an earlier arrival than the fit expects.
        if velocity_3d_kms <= 100.0:
            return None
        if current_height_rsun * R_SUN_KM >= AU_KM:
            return 0.0
        to20 = max(cme_arrival.R0_RS - current_height_rsun, 0.0) * R_SUN_KM / velocity_3d_kms / 3600.0
        T = cme_arrival.dbm_transit_hours(velocity_3d_kms, max(current_height_rsun, cme_arrival.R0_RS))
        return None if T is None else float(round(to20 + T, 1))
