import argparse, contextlib, io, json, os, re, sys, urllib.request
from datetime import datetime, timedelta

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts', 'mining'))
os.chdir(ROOT)
from cme import temporal_input as ti
from soho_c2_source import _bandpass, _warp, apply_map, R_BINS

BASE = 'https://stereo-ssc.nascom.nasa.gov/browse/{t:%Y/%m/%d}/ahead/cor2/1024/'
CACHE = 'data/stereo_browse/jpg'
CAL = 'data/stereo_browse/calibration.npz'
CAL_DAYS = (datetime(2026, 10, 10), datetime(2026, 10, 11))
TEST_DAY = datetime(2026, 10, 12)
_lists = {}


def day_list(day, kinds=('d4c2A', 'n4c2A')):
    key = f'{day:%Y%m%d}'
    if key not in _lists:
        html = urllib.request.urlopen(BASE.format(t=day), timeout=60).read().decode('utf-8', 'ignore')
        _lists[key] = sorted(set(re.findall(r'(\d{8}_\d{6})_([dn][47]c2A)\.jpg', html)))
    return [(datetime.strptime(s, '%Y%m%d_%H%M%S'), k) for s, k in _lists[key] if k in kinds]


def jpg(t, kind):
    name = f'{t:%Y%m%d_%H%M%S}_{kind}.jpg'
    path = os.path.join(CACHE, f'{t:%Y%m%d}', name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = urllib.request.urlopen(BASE.format(t=t) + name, timeout=60).read()
        open(path + '.part', 'wb').write(data); os.replace(path + '.part', path)
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    box = np.zeros_like(g)
    box[:40, 350:675] = 255           # "STEREO Ahead COR2" (rows 11-35 in both products)
    box[978:1018, 350:712] = 255      # timestamp
    g = cv2.inpaint(g, box, 5, cv2.INPAINT_TELEA)
    return cv2.resize(g, (512, 512), interpolation=cv2.INTER_AREA)


def beacon_like(panel512):
    small = cv2.resize(panel512, (256, 256), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (512, 512), interpolation=cv2.INTER_NEAREST)


def hv_pairs(days):
    out = []
    for d in days:
        for t, k in day_list(d):
            m, th = ti.closest_image(ti.SOURCE_COR2A, t)
            if abs(th - t) <= timedelta(minutes=1):
                out.append((t, k, m['id']))
    return out


def calibrate():
    P = hv_pairs(CAL_DAYS)
    print(f'{len(P)} same-time calibration pairs', flush=True)
    yy, xx = np.mgrid[:512, :512]
    rr = np.hypot(xx - 256, yy - 256)
    ring = (rr > 50) & (rr < 220)
    best = []
    for t, k, hid in P[::max(1, len(P) // 6)][:6]:
        hv, so = ti.native_panel(hid), jpg(t, k)
        bh = _bandpass(hv)[ring]
        sc = []
        for ang in np.arange(-6, 6.01, 0.5):
            for s in np.arange(0.80, 1.201, 0.02):
                sc.append((np.corrcoef(bh, _bandpass(_warp(so, ang, s, 0, 0))[ring])[0, 1], ang, s))
        c, ang, s = max(sc)
        for a2 in np.arange(ang - 0.4, ang + 0.41, 0.1):       # refine
            for s2 in np.arange(s - 0.015, s + 0.0151, 0.005):
                c2 = np.corrcoef(bh, _bandpass(_warp(so, a2, s2, 0, 0))[ring])[0, 1]
                if c2 > c:
                    c, ang, s = c2, a2, s2
        (dx, dy), _ = cv2.phaseCorrelate(_bandpass(_warp(so, ang, s, 0, 0)), _bandpass(hv))
        best.append((ang, s, dx, dy))
        print(f'  {t} angle {ang:+.2f} scale {s:.3f} shift ({dx:+.1f},{dy:+.1f}) corr {c:.3f}', flush=True)
    ang, s, dx, dy = [float(np.median([b[i] for b in best])) for i in range(4)]
    P = P[::2]                                             # ~65 pairs is plenty for the LUT
    hv_st = np.array([ti.native_panel(h) for _, _, h in P])
    so_st = np.array([_warp(jpg(t, k), ang, s, dx, dy) for t, k, _ in P])
    valid = (np.median(hv_st, 0) > 3) & (np.median(so_st, 0) > 3)
    rb = np.digitize(rr, R_BINS) - 1
    rbf = rr / (R_BINS[1] - R_BINS[0]) - 0.5
    lut = np.zeros((len(R_BINS), 256), np.float32)
    for b in range(len(R_BINS)):
        m = valid & (rb == b)
        if not m.any():
            continue
        x = so_st[:, m].ravel(); y = hv_st[:, m].ravel().astype(np.float64)
        cnt = np.bincount(x, minlength=256); sm = np.bincount(x, weights=y, minlength=256)
        have = cnt >= 20
        if have.sum() >= 2:
            lut[b] = np.maximum.accumulate(np.interp(np.arange(256), np.flatnonzero(have), sm[have] / cnt[have]))
    mapped = np.array([apply_map(x, rbf, valid, lut) for x in so_st])
    m = np.broadcast_to(valid, mapped.shape)
    corr = np.corrcoef(mapped[m], hv_st[m])[0, 1]
    os.makedirs(os.path.dirname(CAL), exist_ok=True)
    np.savez(CAL, ang=ang, scale=s, dx=dx, dy=dy, lut=lut, valid=valid, n_pairs=len(P))
    print(f'geometry: angle {ang:+.2f} scale {s:.3f} shift ({dx:+.1f},{dy:+.1f}); mapped vs Helioviewer corr {corr:.3f}, '
          f'MAE {np.abs(mapped[m].astype(float) - hv_st[m]).mean():.1f}')


_cal = None


def mapped_panel(t, kind, degrade=False):
    global _cal
    if _cal is None:
        c = np.load(CAL)
        yy, xx = np.mgrid[:512, :512]
        _cal = dict(c=c, rbf=np.hypot(xx - 256, yy - 256) / (R_BINS[1] - R_BINS[0]) - 0.5)
    c = _cal['c']
    p = jpg(t, kind)
    if degrade:
        p = beacon_like(p)
    return apply_map(_warp(p, float(c['ang']), float(c['scale']), float(c['dx']), float(c['dy'])),
                     _cal['rbf'], c['valid'], c['lut'])


def stereo_pair(t_c2, kinds=('d7c2A', 'n7c2A', 'd4c2A', 'n4c2A'), max_off=20):
    cands = [x for d in {t_c2.date(), (t_c2 - timedelta(hours=1)).date()}
             for x in day_list(datetime.combine(d, datetime.min.time()), kinds)]
    cur = min(cands, key=lambda x: abs(x[0] - t_c2), default=None)
    if cur is None or abs(cur[0] - t_c2) > timedelta(minutes=max_off):
        return None
    prevs = [x for x in cands if timedelta(minutes=5) <= cur[0] - x[0] <= timedelta(minutes=40) and x[1] == cur[1]]   # same product (d7 vs n7 differ)
    if not prevs:
        return None
    prev = max(prevs, key=lambda x: x[0])
    a, b = mapped_panel(*cur), mapped_panel(*prev)
    return (a, b, cur) if ti.frames_compatible(a, b) else None


def accept():
    from cme.cme_pipeline import CMEAutomationPipeline
    with contextlib.redirect_stdout(io.StringIO()):
        pipe = CMEAutomationPipeline(enable_gcs=False)
    out = 'data/stereo_browse/accept'
    os.makedirs(out, exist_ok=True)
    blank = np.zeros((512, 512), np.uint8)
    rows = []
    P = hv_pairs([TEST_DAY])
    for i, (t, k, hid) in enumerate(P):
        cur_h = ti.native_panel(hid)
        ph, tph = ti.previous_image(ti.SOURCE_COR2A, t, cur_h)
        prevs = [x for x in day_list(TEST_DAY) if timedelta(minutes=5) <= t - x[0] <= timedelta(minutes=40) and x[1] == k]
        if ph is None or not prevs:
            continue
        pj = max(prevs, key=lambda x: x[0])
        variants = {'hv': (cur_h, ti.native_panel(ph['id'])),
                    'jpg': (mapped_panel(t, k), mapped_panel(*pj)),
                    'beacon': (mapped_panel(t, k, True), mapped_panel(*pj, degrade=True))}
        masks = {}
        for name, (c, p) in variants.items():
            path = os.path.join(out, f'{name}_{t:%Y%m%d_%H%M%S}_d4c2A_temporal.png')
            ti.save_composite(path, ti.build_input(c, blank, p, blank))
            with contextlib.redirect_stdout(io.StringIO()):
                r = pipe.process_image(path, save_overlay=False, return_visuals=True)
            masks[name] = np.isin(r['mask'][:, :512], [1, 2])
        row = {'time': f'{t}'}
        for name in ('jpg', 'beacon'):
            a, b = masks['hv'], masks[name]
            den = a.sum() + b.sum()
            row[f'dice_{name}'] = round(float(2 * (a & b).sum() / den), 3) if den else 1.0
            row[f'px_{name}'] = int(b.sum())
        row['px_hv'] = int(masks['hv'].sum())
        rows.append(row)
        print(row, flush=True)
    det = lambda px: px >= 2000
    s = {'frames': len(rows)}
    for name in ('jpg', 'beacon'):
        s[name] = {'detect_agree': sum(det(r['px_hv']) == det(r[f'px_{name}']) for r in rows),
                   'extra_detect': sum(det(r[f'px_{name}']) and not det(r['px_hv']) for r in rows),
                   'missed': sum(det(r['px_hv']) and not det(r[f'px_{name}']) for r in rows),
                   'mean_dice_when_hv_detects': round(float(np.mean([r[f'dice_{name}'] for r in rows if det(r['px_hv'])])), 3)
                   if any(det(r['px_hv']) for r in rows) else None}
    s['hv_detections'] = sum(det(r['px_hv']) for r in rows)
    json.dump({'summary': s, 'rows': rows}, open('reports/stereo_browse_acceptance.json', 'w'), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['calibrate', 'accept'])
    {'calibrate': calibrate, 'accept': accept}[ap.parse_args().cmd]()
