
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from datetime import datetime, timedelta

import cv2
import numpy as np

from cme import temporal_input as ti
from cme.cme_arrival import front_geometry, predict_arrival

R_SUN_LASCO = 40.0          # px/Rs on the 512x512 LASCO panel
COMPONENT_MIN_PX = 300      # mask components below this are ignored for clustering
CLUSTER_MIN_PX = 2000       # = cme_pipeline.MIN_GCS_EVIDENCE_PX: a reportable CME in LASCO
CLUSTER_GAP_DEG = 20.0      # components closer than this in PA are one CME (human masks: <= 16 deg)
EVENT_PA_TOL = 40.0         # a cluster continues an open event if its PA is within this
EVENT_MAX_GAP = timedelta(minutes=75)   # an event closes after this long without a matching cluster
SPEED_MAX_LE_RS = 6.0       # leading edges beyond this are clipped by the C2 field of view
NEW_ERUPTION_PEAK_RS = 6.5  # an event whose front passed this ...
NEW_ERUPTION_DROP_RS = 2.5  # ... and a cluster whose front is this much lower = new CME
RS_KM = 696000.0
# Long-gap fallback (2026-10-06): when the ~12 min running difference gives no LASCO CME, the C2
# frame is re-run against a base 50-75 min earlier with the Limb Expert only (no Halo escalation:
# a 60 min difference brightens slow streamer changes all round the occulter and tripped the Rule 7
# trigger in 53 of 111 fallback runs, 2025-09-17 replay). Frames detected by the short difference
# are unchanged. A fallback mask that GCS still fits as a Halo is discarded, and an event seen only
# in fallback frames needs FALLBACK_EVENT_FRAMES frames, because consecutive fallback frames share
# most of their base. Env CME_LONG_GAP_FALLBACK=0 disables.
LONG_GAP_FALLBACK = os.environ.get('CME_LONG_GAP_FALLBACK', '1') == '1'
# Limb Expert used ONLY for the long-gap fallback composite (the short-difference path keeps the
# production model). Promoted 2026-10-07 by the owner from cme_unet_limb_gapaug_candidate.pth
# (gap-augmented fine-tune; gap60 LASCO Dice valid 0.661 -> 0.713, test 0.667 -> 0.745, slow
# 0.668 -> 0.812, but 12-min limb test 0.741 -> 0.707, hence fallback-only).
# CME_LONG_GAP_MODEL_PATH="" uses the production Limb Expert for the fallback as before.
LONG_GAP_MODEL_PATH = os.environ.get('CME_LONG_GAP_MODEL_PATH', os.path.join(ROOT, 'model', 'cme_unet_limb_longgap.pth'))
if LONG_GAP_MODEL_PATH and not os.path.exists(LONG_GAP_MODEL_PATH):
    print(f'[warn] long-gap model {LONG_GAP_MODEL_PATH} not found: fallback uses the production Limb Expert')
    LONG_GAP_MODEL_PATH = ''
_fallback_pipelines = {}
# Extra, longer fallback bases tried only when the ~60 min one finds nothing (2026-10-08 experiment,
# default off). Very slow CMEs (visibility < 1 at 60 min) became visible at 90-120 min on dev data
# (8 event-level misses: 60 min 0/8, 90 min 2/8, 120 min 3/8), but a 120 min base also showed a
# cluster on 10/50 CDAW-quiet frames (60 min: 0/49), so it relies on the long-gap event rules
# (3 frames + 0.3 Rs rise). CME_LONG_GAP_EXTRA_TIERS="120" enables.
LONG_GAP_EXTRA_TIERS = [int(x) for x in os.environ.get('CME_LONG_GAP_EXTRA_TIERS', '').split(',') if x.strip()]


def _base_near(t_l, cur_l, minutes, tol=15):
    seen = set()
    for back in (minutes, minutes - 5, minutes + 5, minutes - 10, minutes + 10, minutes - tol, minutes + tol):
        m, t = ti.closest_image(ti.SOURCE_C2, t_l - timedelta(minutes=back))
        if m['id'] in seen or not (minutes - tol <= (t_l - t).total_seconds() / 60 <= minutes + tol):
            continue
        seen.add(m['id'])
        if ti.frames_compatible(cur_l, ti.native_panel(m['id'])) and not ti.is_dim_flicker(ti.SOURCE_C2, m['id'], t):
            return m, t
    return None, None


def _fallback_pipeline(pipeline):
    if not LONG_GAP_MODEL_PATH:
        return pipeline
    key = id(pipeline)
    if key not in _fallback_pipelines:
        from cme.cme_pipeline import CMEAutomationPipeline
        _fallback_pipelines[key] = CMEAutomationPipeline(model_path=LONG_GAP_MODEL_PATH,
                                                         enable_gcs=pipeline.enable_gcs)
    fb = _fallback_pipelines[key]
    fb.enable_gcs = pipeline.enable_gcs
    return fb
FALLBACK_EVENT_FRAMES = 3
# ... and its leading edge must rise this far above its first detection: a 150 km/s CME rises
# ~0.3 Rs in 24 min, while stationary long-gap features (slowly evolving streamers) stay within
# 0.1 Rs (2019-06-12 quiet replay PA 275: 0.01 Rs; matched CDAW CMEs >= 0.37 Rs, 2026-10-06).
FALLBACK_MIN_RISE_RS = 0.3
# Event splitting / matching (2026-10-07). Slow CMEs seen in long-gap frames never reach the 6.5 Rs
# peak of the NEW_ERUPTION rule, so consecutive slow CMEs merged into one event (2025-09-18 16:00-00:00,
# 36 frames, CDAW 15:36 + 16:48 + 23:12). When the cluster or the event is long-gap only, a front
# FALLBACK_NEW_ERUPTION_DROP_RS below the event's peak starts a new event.
FALLBACK_NEW_ERUPTION_DROP_RS = 1.0
LE_MATCH_COST_DEG_PER_RS = 15.0   # among open events within EVENT_PA_TOL, prefer the closest front height
SPEED_DROP_STOP_RS = 0.5          # the speed fit stops at the first front this far below the running maximum
# Owner decision 2026-10-07 (option a): an event becomes a Full Halo (and alerts as one) only after
# HALO_CONFIRM_FRAMES consecutive processed frames routed to Halo mode. Single-frame Halos from the
# Rule 7 trigger (2019-06-12 05:24 / 07:12 quiet replay, raw AW 205-210) are not reported.
HALO_CONFIRM_FRAMES = 2


def _ang(a, b):
    return abs(((a - b) + 180.0) % 360.0 - 180.0)


def _circ_mean(deg, w=None):
    r = np.radians(np.asarray(deg, float))
    return float((np.degrees(np.arctan2(np.average(np.sin(r), weights=w), np.average(np.cos(r), weights=w))) + 360.0) % 360.0)


_Y, _X = np.mgrid[0:512, 0:512]
_PA = (np.degrees(np.arctan2(-(_X - 256.0), 256.0 - _Y)) + 360.0) % 360.0
_R = np.hypot(_X - 256.0, _Y - 256.0) / R_SUN_LASCO


def _occupancy(sel):
    return np.bincount(_PA[sel].astype(int) % 360, minlength=360) >= 2


def _aw(occ):
    if occ.all():
        return 360.0
    if not occ.any():
        return 0.0
    run = best = 0
    for e in np.concatenate([~occ, ~occ]):
        run = run + 1 if e else 0
        best = max(best, run)
    return float(360 - min(best, 360))


def lasco_clusters(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= COMPONENT_MIN_PX]
    occ = {i: _occupancy(lab == i) for i in comps}
    parent = {i: i for i in comps}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    bins = np.arange(360)
    for a in comps:
        for b in comps:
            if a < b and find(a) != find(b):
                da, db = bins[occ[a]], bins[occ[b]]
                d = np.abs(((da[:, None] - db[None, :]) + 180) % 360 - 180).min()
                if d <= CLUSTER_GAP_DEG:
                    parent[find(b)] = find(a)
    groups = {}
    for i in comps:
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        sel = np.isin(lab, members)
        px = int(sel.sum())
        if px < CLUSTER_MIN_PX:
            continue
        out.append({'pa': round(_circ_mean(_PA[sel]), 1), 'aw': round(_aw(_occupancy(sel)), 1),
                    'le_rs': round(float(np.percentile(_R[sel], 98)), 2), 'px': px})
    return sorted(out, key=lambda c: -c['px'])


def process_frame(pipeline, request_time, frames_dir, seen_c2_ids=()):
    comp, meta = ti.fetch_operational_pair(request_time)
    if meta.get('lasco_id') in seen_c2_ids:
        return None, 'C2 frame already processed'
    if comp is None:
        return None, meta.get('skip_reason', 'no compatible previous C2 frame')
    seam = ti.seam_artifact_score(comp)
    if seam >= ti.SEAM_ARTIFACT_MAX:
        return None, f'C2 frame has a block/seam defect (score {seam:.2f})'
    t_l = datetime.strptime(meta['lasco_time'], '%Y-%m-%d %H:%M:%S')
    day_dir = os.path.join(frames_dir, f'{t_l:%Y%m%d}')
    os.makedirs(day_dir, exist_ok=True)
    path = os.path.join(day_dir, f'op_{t_l:%Y%m%d_%H%M%S}_d4c2A_temporal.png')
    ti.save_composite(path, comp)
    res = pipeline.process_image(path, save_overlay=False, return_visuals=True)
    prm, mask = res['params'], res['mask']
    lasco = np.isin(mask[:, 512:], [1, 2])
    gap_min, fallback, fallback_note = meta.get('lasco_gap_min'), False, None
    if LONG_GAP_FALLBACK and lasco.sum() < CLUSTER_MIN_PX:
        cur_l = ti.native_panel(meta['lasco_id'])
        notes = []
        for tier in [60] + LONG_GAP_EXTRA_TIERS:   # stop at the first tier that finds a CME
            if tier == 60:
                pb, tb = ti.long_gap_previous(ti.SOURCE_C2, t_l, cur_l)
            else:
                pb, tb = _base_near(t_l, cur_l, tier)
            if pb is None:
                notes.append(f'no compatible C2 frame ~{tier} min before')
                continue
            compg = comp.copy()
            compg[:, 512:] = ti.build_panel_channels(cur_l, ti.native_panel(pb['id']))
            seamg = ti.seam_artifact_score(compg)
            if seamg >= ti.SEAM_ARTIFACT_MAX:
                notes.append(f'gap{tier} composite has a seam defect ({seamg:.2f})')
                continue
            pathg = path.replace('_d4c2A_temporal.png', f'_gap{tier}_d4c2A_temporal.png')
            ti.save_composite(pathg, compg)
            resg = _fallback_pipeline(pipeline).process_image(pathg, save_overlay=False, return_visuals=True,
                                                              allow_halo=False)
            lascog = np.isin(resg['mask'][:, 512:], [1, 2])
            if resg['params'].get('gcs_is_halo_mode'):
                notes.append(f'gap{tier} mask fitted as Halo: discarded')
            elif lascog.sum() >= CLUSTER_MIN_PX:
                prm, mask, lasco, path, fallback = resg['params'], resg['mask'], lascog, pathg, True
                gap_min = round((t_l - tb).total_seconds() / 60, 1)
                seam = seamg
                break
            os.remove(pathg)
        fallback_note = '; '.join(notes) or None
    halo = bool(prm.get('gcs_is_halo_mode'))
    clusters = lasco_clusters(lasco)
    if halo and clusters:   # a Full Halo is one CME, however many lobes its mask has
        sel = lasco
        clusters = [{'pa': 'Halo', 'aw': round(_aw(_occupancy(sel)), 1),
                     'le_rs': round(float(np.percentile(_R[sel], 98)), 2), 'px': int(sel.sum())}]
    rec = {'lasco_time': f'{t_l:%Y-%m-%d %H:%M:%S}', 'lasco_id': meta['lasco_id'],
           'stereo_time': meta.get('stereo_time'), 'stereo_available': meta['stereo_available'],
           'stereo_reason': meta.get('stereo_reason'), 'file': path.replace('\\', '/'),
           'lasco_px': int(lasco.sum()), 'stereo_px': int(np.isin(mask[:, :512], [1, 2]).sum()),
           'clusters': clusters, 'halo_mode': halo, 'diff_gap_min': gap_min, 'long_gap_fallback': fallback,
           'fallback_note': fallback_note,
           'gcs': {k: prm.get(f'gcs_{k}') for k in ('lon', 'lat', 'tilt', 'half_angle', 'aspect_ratio', 'height',
                                                    'mean_iou', 'low_confidence', 'unconstrained_view',
                                                    'hazard_level', 'earth_directed', 'earth_separation_deg')}}
    return rec, None


def event_reportable(e, min_frames=2):
    if e['is_halo']:
        return True
    if not e['pas']:
        return False   # only unconfirmed single-frame Halo detections
    n = len(e['track'])
    le = [x[1] for x in e['track']]
    if e.get('short_gap_frames', n) == 0:
        return n >= max(min_frames, FALLBACK_EVENT_FRAMES) and max(le) - le[0] >= FALLBACK_MIN_RISE_RS
    # Mostly long-gap events need the same outward motion, unless the front is already at the field
    # edge (a fast CME leaving C2 looks stationary): 2019-06-12 quiet replay with the 120 min tier,
    # PA 275 feature, 2 short + 10 long-gap frames, front 6.1-6.3 Rs for 12 frames (2026-10-08).
    # Long-lived only (>= 6 frames; stationary features persist, while a real CME seen in 4 noisy frames,
    # CDAW 2025-09-18 11:24 front 4.8/4.4/4.6/4.7, must survive); rise = largest later-minus-earlier front.
    fwd_rise = max((max(le[i + 1:]) - le[i] for i in range(len(le) - 1)), default=0.0)
    if n - e.get('short_gap_frames', n) >= n / 2 and n >= 6 and fwd_rise < FALLBACK_MIN_RISE_RS and max(le) < 7.0:
        return False
    return n >= min_frames


def _hazard_rank(h):
    h = str(h or '').upper()
    return 3 if ('SEVERE' in h or 'HIGH' in h) else 2 if 'MODERATE' in h else 0


class EventTracker:

    def __init__(self, state=None):
        state = state or {}
        self.open = state.get('open', [])
        self.closed_ids = set(state.get('closed_ids', []))
        self.seq = state.get('seq', 0)

    def to_state(self):
        return {'open': self.open, 'closed_ids': sorted(self.closed_ids)[-500:], 'seq': self.seq}

    def update(self, rec):
        t = datetime.strptime(rec['lasco_time'], '%Y-%m-%d %H:%M:%S')
        closed = [e for e in self.open if t - datetime.fromisoformat(e['last_seen']) > EVENT_MAX_GAP]
        self.open = [e for e in self.open if e not in closed]
        for e in closed:
            e['status'] = 'closed'
            self.closed_ids.add(e['event_id'])
        used = set()
        halo_hit = set()
        biggest = rec['clusters'][0] if rec['clusters'] else None
        fallback_rec = bool(rec.get('long_gap_fallback'))
        for c in rec['clusters']:
            best, best_cost = None, None
            for e in self.open:
                if e['event_id'] in used:
                    continue
                e_halo = e['is_halo'] or e.get('halo_run', 0) > 0
                if (fallback_rec or c['pa'] == 'Halo') and (e_halo or c['pa'] == 'Halo') and \
                        (fallback_rec or e.get('short_gap_frames', 1) == 0):
                    continue   # long-gap frames and Halo frames never merge (Halo authority is short-gap only)
                if fallback_rec and not e['pas']:
                    continue   # ... nor does a long-gap frame join an event made only of (unconfirmed) Halo frames
                if c['pa'] == 'Halo' and e_halo:
                    d = 0.0
                elif c['pa'] == 'Halo' or e['is_halo'] or e.get('pa') is None:
                    d = EVENT_PA_TOL / 2   # a halo absorbs / continues any open event, after halo-halo
                else:
                    d = _ang(c['pa'], e['pa'])
                # A front far below an event that already left the field is a new eruption in the
                # same direction (2025-11-04 04:24: 4.1 Rs after 7.8 Rs).
                peak = max(le for _, le, _ in e['track'])
                if peak >= NEW_ERUPTION_PEAK_RS and c['le_rs'] < peak - NEW_ERUPTION_DROP_RS:
                    continue
                if c['pa'] != 'Halo' and (fallback_rec or e.get('short_gap_frames', 1) == 0) and \
                        c['le_rs'] < peak - FALLBACK_NEW_ERUPTION_DROP_RS:
                    continue
                if d > EVENT_PA_TOL:
                    continue
                cost = d + LE_MATCH_COST_DEG_PER_RS * abs(c['le_rs'] - e['track'][-1][1])
                if best_cost is None or cost < best_cost:
                    best, best_cost = e, cost
            if best is None:
                self.seq += 1
                best = {'event_id': f"CME_{t:%Y%m%d_%H%M}_{self.seq:04d}", 'first_seen': t.isoformat(),
                        'status': 'open', 'pas': [], 'pa': None, 'track': [], 'aw_max': 0.0, 'is_halo': False,
                        'halo_run': 0, 'hazard': 'None', 'gcs': None, 'files': [], 'short_gap_frames': 0}
                self.open.append(best)
            used.add(best['event_id'])
            best['last_seen'] = t.isoformat()
            best['track'].append([t.isoformat(), c['le_rs'], c['px']])
            best['files'].append(rec['file'])
            if not rec.get('long_gap_fallback'):
                best['short_gap_frames'] = best.get('short_gap_frames', 0) + 1
            best.setdefault('track_fallback', [False] * (len(best['track']) - 1)).append(fallback_rec)
            best['aw_max'] = max(best['aw_max'], c['aw'])
            if c['pa'] == 'Halo':
                halo_hit.add(best['event_id'])
                best['halo_run'] = best.get('halo_run', 0) + 1
                if best['halo_run'] >= HALO_CONFIRM_FRAMES:
                    best['is_halo'] = True
            else:
                best['pas'].append(c['pa'])
            best['pa'] = 'Halo' if best['is_halo'] else (round(_circ_mean(best['pas']), 1) if best['pas'] else None)
            g = rec['gcs']
            # Hazard and GCS come from short-gap frames only: a long-gap mask spans an hour of motion
            # (2019-06-12 quiet replay: fallback fits raised a false halo event from Moderate to High).
            # An unconfirmed Halo frame does not set them either.
            if c is biggest and g.get('height') and not fallback_rec and (c['pa'] != 'Halo' or best['is_halo']):
                if _hazard_rank(g.get('hazard_level')) >= _hazard_rank(best['hazard']):
                    best['hazard'] = g.get('hazard_level')
                if best['gcs'] is None or (g.get('mean_iou') or 0) > (best['gcs'].get('mean_iou') or 0):
                    best['gcs'] = dict(g, time=t.isoformat(), file=rec['file'])
        for e in self.open:   # Halo confirmation needs CONSECUTIVE processed frames
            if e['event_id'] not in halo_hit:
                e['halo_run'] = 0
        return closed

    def close_all(self):
        closed = self.open
        for e in closed:
            e['status'] = 'closed'
            self.closed_ids.add(e['event_id'])
        self.open = []
        return closed


def event_speed_kms(e):
    fb = e.get('track_fallback') or [False] * len(e['track'])
    track = e['track']
    if sum(not f for f in fb) >= 2:
        track = [p for p, f in zip(e['track'], fb) if not f]
    pts = []
    for t, le, _ in track:
        if pts and le < max(p[1] for p in pts) - SPEED_DROP_STOP_RS:
            break   # end of the rising run (later frames: trailing material or the next CME)
        pts.append((datetime.fromisoformat(t), le))
        if le >= SPEED_MAX_LE_RS:
            break
    if len(pts) < 2 or (pts[-1][0] - pts[0][0]).total_seconds() < 600:
        return None
    s = np.array([(p[0] - pts[0][0]).total_seconds() for p in pts])
    v = float(np.polyfit(s, [p[1] for p in pts], 1)[0] * RS_KM)
    return round(v, 0) if v > 0 else None


def event_arrival(e, speed):
    if not (e['is_halo'] or _hazard_rank(e['hazard']) >= 2) or not speed or not e['track']:
        return {}
    t, le, _ = max(e['track'], key=lambda p: p[1])
    g = e.get('gcs') or {}
    geo = front_geometry(g.get('half_angle'), g.get('aspect_ratio'), g.get('earth_separation_deg'))
    return predict_arrival(t, le, speed, geo) or {}


def event_summary(e):
    g = e.get('gcs') or {}
    v = event_speed_kms(e)
    a = event_arrival(e, v)
    return {
        'event_id': e['event_id'], 'source': 'operations', 'status': e['status'],
        'first_seen_utc': e['first_seen'].replace('T', ' '), 'last_seen_utc': e['last_seen'].replace('T', ' '),
        'target_time_utc': e['last_seen'].replace('T', ' '), 'frame_index': len(e['track']),
        'total_frames': len(e['track']),
        'central_pa_deg': e['pa'], 'angular_width_deg': e['aw_max'], 'is_halo': e['is_halo'],
        'leading_edge_rs': max(le for _, le, _ in e['track']), 'velocity_kms': v,
        'gcs_lon_deg': g.get('lon'), 'gcs_lat_deg': g.get('lat'), 'gcs_height_rs': g.get('height'),
        'gcs_half_angle_deg': g.get('half_angle'), 'gcs_mean_iou': g.get('mean_iou'),
        'gcs_low_confidence': g.get('low_confidence'), 'gcs_unconstrained_view': g.get('unconstrained_view'),
        'gcs_earth_directed': g.get('earth_directed'),
        'earth_hazard_level': e['hazard'], 'image_path': g.get('file') or (e['files'][-1] if e['files'] else None),
        'arrival_utc': a.get('arrival_utc'), 'arrival_earliest_utc': a.get('arrival_earliest_utc'),
        'arrival_latest_utc': a.get('arrival_latest_utc'), 'transit_hours': a.get('transit_hours'),
        'arrival_speed_kms': a.get('arrival_speed_kms'),
        'arrival_elevo_utc': a.get('arrival_elevo_utc'), 'elevo_delta_deg': a.get('elevo_delta_deg'),
        'elevo_lambda_deg': a.get('elevo_lambda_deg'), 'elevo_f': a.get('elevo_f'),
    }
