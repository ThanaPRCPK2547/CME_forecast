
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import math
from datetime import datetime, timedelta

AU_KM = 149597870.7
RS_KM = 695700.0
# Drag-based model (Vrsnak et al. 2013, Solar Phys. 285, 295), started at 20 Rs.
# GAMMA and W_KMS were fitted on Richardson & Cane disturbance times (shock when present) for
# 1996-2008 with CDAW linear speeds as input, then checked once on 2009 onward (141 events):
# MAE 12.3 h, bias -5.0 h; old (v + 450)/2 formula 17.6 h, median-transit guess 14.1 h
# (reports/arrival_eval.json). W_KMS is an empirical fit that absorbs the plane-of-sky speed
# bias, not the measured solar wind speed. That check is apex-only (no CME direction).
GAMMA = 0.7e-7          # km^-1
W_KMS = 650.0
R0_RS = 20.0
# 10th-90th percentile of predicted-minus-observed on 1996-2008 (-22.0 h to +14.5 h);
# 78% of the 2009-onward arrivals fall inside the window.
EARLY_HOURS = 14.5
LATE_HOURS = 22.0
MIN_SPEED_KMS = 100.0
# ElEvo elliptical front (Moestl et al. 2015), as in notebooks/CME arrival 2569.ipynb:
# f = clip(0.7 + 0.3 kappa, 0.7, 0.95). The half-width is the GCS angular radius alpha + asin(kappa),
# the same radius the hazard rule uses. Reported as arrival_elevo_utc next to the validated apex
# arrival_utc; not validated (the R&C check above has no directions).
F_MIN, F_MAX = 0.7, 0.95


def simple_transit_hours(v, r0_rs):
    if v <= MIN_SPEED_KMS:
        return None
    return max(AU_KM - r0_rs * RS_KM, 0.0) / ((v + 450.0) / 2.0) / 3600.0


def _dbm_r(t, v0, r0, gamma, w):
    dv = v0 - w
    if dv == 0:
        return r0 + w * t
    s = 1.0 if dv > 0 else -1.0
    return s / gamma * math.log(1.0 + s * gamma * dv * t) + w * t + r0


def dbm_speed(t, v0, gamma=GAMMA, w=W_KMS):
    dv = v0 - w
    s = 1.0 if dv >= 0 else -1.0
    return dv / (1.0 + s * gamma * dv * t) + w


def dbm_transit_hours(v0, r0_rs, gamma=GAMMA, w=W_KMS, target_km=AU_KM):
    if v0 <= MIN_SPEED_KMS:
        return None
    r0 = r0_rs * RS_KM
    if r0 >= target_km:
        return 0.0
    lo, hi = 0.0, 3600.0
    while _dbm_r(hi, v0, r0, gamma, w) < target_km:
        hi *= 2.0
        if hi > 3.0e7:
            return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _dbm_r(mid, v0, r0, gamma, w) < target_km:
            lo = mid
        else:
            hi = mid
    return hi / 3600.0


def elevo_params(R, lam_deg, f):
    lam = math.radians(lam_deg)
    theta = math.atan(f * f * math.tan(lam))
    omega = (f * f - 1.0) * math.cos(theta) ** 2 + 1.0
    b = R * omega * math.sin(lam) / (math.cos(lam - theta) + omega * math.sin(lam))
    return b / f, b, R - b


def elevo_factor(delta_deg, lam_deg, f):
    # distance of the front along delta, per unit apex distance (the ellipse scales with R)
    if delta_deg is None or lam_deg is None or abs(delta_deg) >= lam_deg:
        return None
    _, b, c = elevo_params(1.0, lam_deg, f)
    d = math.radians(delta_deg)
    inside = (b * b - c * c) * f * f * math.sin(d) ** 2 + b * b * math.cos(d) ** 2
    if inside < 0:
        return None
    return c * math.cos(d) + math.sqrt(inside) / (f * f * math.sin(d) ** 2 + math.cos(d) ** 2)


def front_geometry(half_angle, kappa, delta_deg):
    if half_angle is None or delta_deg is None:
        return None
    k = min(max(kappa if kappa is not None else 0.3, 0.05), 0.9)
    lam = min(half_angle + math.degrees(math.asin(k)), 89.0)
    f = min(max(0.7 + 0.3 * k, F_MIN), F_MAX)
    return {'lambda_deg': round(lam, 1), 'f': round(f, 3), 'delta_deg': round(abs(delta_deg), 1)}


def _arrival(t20, v0, k):
    T = dbm_transit_hours(v0, R0_RS, target_km=AU_KM / k)
    return None if T is None else (t20 + timedelta(hours=T), k * dbm_speed(T * 3600.0, v0))


def predict_arrival(t_obs, le_rs, v0, geometry=None):
    if not v0 or v0 <= MIN_SPEED_KMS or le_rs is None:
        return None
    t_obs = datetime.fromisoformat(str(t_obs).replace(' ', 'T'))
    t20 = t_obs + timedelta(seconds=max(R0_RS - le_rs, 0.0) * RS_KM / v0)
    apex = _arrival(t20, v0, 1.0)
    if apex is None:
        return None
    t, v = apex
    fmt = lambda d: d.strftime('%Y-%m-%d %H:%M')
    out = {'arrival_utc': fmt(t), 'arrival_earliest_utc': fmt(t - timedelta(hours=EARLY_HOURS)),
           'arrival_latest_utc': fmt(t + timedelta(hours=LATE_HOURS)),
           'transit_hours': round((t - t_obs).total_seconds() / 3600.0, 1), 'arrival_speed_kms': round(v, 0)}
    k = elevo_factor(geometry['delta_deg'], geometry['lambda_deg'], geometry['f']) if geometry else None
    fl = _arrival(t20, v0, k) if k else None
    if fl:
        out.update({'arrival_elevo_utc': fmt(fl[0]), 'arrival_elevo_speed_kms': round(fl[1], 0),
                    'elevo_lambda_deg': geometry['lambda_deg'], 'elevo_f': geometry['f'],
                    'elevo_delta_deg': geometry['delta_deg']})
    return out
