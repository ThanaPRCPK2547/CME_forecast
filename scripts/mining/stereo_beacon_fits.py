import argparse, contextlib, io, json, os, re, sys, urllib.request
from datetime import datetime, timedelta

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts', 'mining'))
os.chdir(ROOT)
from cme import temporal_input as ti
from soho_c2_source import _bandpass, apply_map, R_BINS

BASE = 'https://stereo-ssc.nascom.nasa.gov/data/beacon/ahead/secchi/img/cor2/{t:%Y%m%d}/'
CACHE = 'data/stereo_beacon_fits'
CAL = 'data/stereo_beacon_fits/calibration.npz'          # rendering v1 (model cme_unet_stereo_beacon.pth, 9p)
CALS = {'v1': CAL, 'v2': 'data/stereo_beacon_fits/calibration_v2.npz'}
LUT_VERSION = os.environ.get('CME_BEACON_RENDER', 'v1')
CAL_DAYS = (datetime(2026, 10, 10), datetime(2026, 10, 11))
TEST_DAYS = (datetime(2026, 10, 12), datetime(2026, 10, 13))
HV_RS_HALF = 15.0           # Helioviewer COR2 panel half-width in solar radii (Rule 3)
_lists = {}


def day_list(day):
    key = f'{day:%Y%m%d}'
    if key not in _lists:
        try:
            html = urllib.request.urlopen(BASE.format(t=day), timeout=60).read().decode('utf-8', 'ignore')
        except Exception:
            html = ''
        names = set(re.findall(r'(\d{8}_\d{6})_d7c2A\.fts', html))
        d = os.path.join(CACHE, key)
        if os.path.isdir(d):
            names |= {f[:15] for f in os.listdir(d) if f.endswith('_d7c2A.fts')}
        _lists[key] = sorted(names)
    return [datetime.strptime(s, '%Y%m%d_%H%M%S') for s in _lists[key]]


_good = {}


def good(t):
    if t not in _good:
        from astropy.io import fits
        try:
            _good[t] = int(fits.getheader(fits_path(t)).get('NMISSING', 0)) == 0 and pixel_noise(t) < NOISE_MAX
        except Exception:
            _good[t] = False
    return _good[t]


NOISE_MAX = 0.001


def pixel_noise(t):
    from astropy.io import fits
    d = np.flipud(fits.getdata(fits_path(t)).astype(np.float32))
    v = np.log10(np.clip(d, 1, None))
    yy, xx = np.mgrid[:v.shape[0], :v.shape[1]]
    r = np.hypot(xx - v.shape[1] / 2, yy - v.shape[0] / 2)
    return float(np.mean(np.abs(v - cv2.medianBlur(v, 3))[(r > 40) & (r < 110)]))


def _listed_between(t0, t1):
    out, d = [], datetime.combine(t0.date(), datetime.min.time())
    while d <= t1:
        out += [t for t in day_list(d) if t0 <= t <= t1]
        d += timedelta(days=1)
    return out


def frames_between(t0, t1):
    out, d = [], datetime.combine(t0.date(), datetime.min.time())
    while d <= t1:
        out += [t for t in day_list(d) if t0 <= t <= t1 and good(t)]
        d += timedelta(days=1)
    return out


def fits_path(t):
    p = os.path.join(CACHE, f'{t:%Y%m%d}', f'{t:%Y%m%d_%H%M%S}_d7c2A.fts')
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        data = urllib.request.urlopen(BASE.format(t=t) + os.path.basename(p), timeout=60).read()
        open(p + '.part', 'wb').write(data); os.replace(p + '.part', p)
    return p


def _native(t):
    from astropy.io import fits
    with fits.open(fits_path(t)) as h:
        hd, d = h[0].header, h[0].data.astype(np.float32)
    if int(hd.get('POLAR', 0)) != 1001:
        raise ValueError(f'{t}: POLAR {hd.get("POLAR")} is not total brightness')
    # Bias: one exposure (DATAAVG ~1.25 x BIASMEAN) or a sum of two (~2.5 x, bias counted twice).
    n_sum = 2 if float(hd['DATAAVG']) / float(hd['BIASMEAN']) > 1.9 else 1
    d = (d - n_sum * float(hd['BIASMEAN'])) / n_sum
    v = np.flipud(np.log10(np.clip(d / float(hd['EXPTIME']), 1.0, None)))   # FITS row 0 is the bottom row
    # Two onboard processing chains (IP_00_19 '117 70 4 ...' / '117 40 76 ...') differ by ~2x in DN.
    # Normalise each frame by its own median log brightness in a coronal ring (32-110 native px from
    # Sun centre), so background, pairing and calibration see one scale.
    yy, xx = np.mgrid[:v.shape[0], :v.shape[1]]
    r = np.hypot(xx - (float(hd['CRPIX1']) - 1), yy - ((v.shape[0] - 1) - (float(hd['CRPIX2']) - 1)))
    return hd, v - float(np.median(v[(r > 32) & (r < 110)]))


BG_DAYS, BG_PCT = 2, 10
# Bump when _native() / good() change: background files carry this tag so a cache built by other code is
# never reused (2026-10-19: 10-12/13 backgrounds left by an older version failed the whole acceptance run).
PROC_VERSION = 'bias-nsum-median-noise1e-3-bgevery3'
BG_STRIDE = 3          # every 3rd clean frame of the BG_DAYS window (~30 frames): 3x fewer downloads for old days


def background(t):
    day = datetime.combine(t.date(), datetime.min.time())
    path = os.path.join(CACHE, 'background', f'{day:%Y%m%d}_{PROC_VERSION}.npy')
    if not os.path.exists(path):
        L = _listed_between(day - timedelta(days=BG_DAYS), day - timedelta(seconds=1))[::BG_STRIDE]
        L = [x for x in L if good(x)]
        if len(L) < 15:
            raise RuntimeError(f'background for {day:%Y-%m-%d}: only {len(L)} beacon frames in the previous {BG_DAYS} days')
        stack = np.stack([_native(x)[1] for x in L])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, np.percentile(stack, BG_PCT, axis=0).astype(np.float32))
    return np.load(path)


def raw_panel(t, d_ang=0.0, d_scale=1.0, dx=0.0, dy=0.0):
    hd, v = _native(t)
    v = v - background(t)
    n = v.shape[0]
    cx, cy = float(hd['CRPIX1']) - 1, (n - 1) - (float(hd['CRPIX2']) - 1)
    hv_asec = 2 * HV_RS_HALF * float(hd['RSUN']) / 512.0     # arcsec per Helioviewer pixel
    scale = float(hd['CDELT1']) / hv_asec * d_scale
    M = cv2.getRotationMatrix2D((cx, cy), float(hd['CROTA']) + d_ang, scale)
    M[:, 2] += (255.5 - cx + dx, 255.5 - cy + dy)
    ones = cv2.warpAffine(np.ones_like(v), M, (512, 512), flags=cv2.INTER_NEAREST, borderValue=0)
    out = cv2.warpAffine(v, M, (512, 512), flags=cv2.INTER_LINEAR, borderValue=0)
    out[ones < 0.5] = np.nan
    return out


def to_u8(v, lo, hi):
    return np.where(np.isnan(v), 0, np.clip((v - lo) / (hi - lo) * 255, 1, 255)).astype(np.uint8)


def hv_pairs(days):
    out = []
    for d in days:
        for t in day_list(d):
            if not good(t):
                continue
            m, th = ti.closest_image(ti.SOURCE_COR2A, t)
            if abs(th - t) <= timedelta(minutes=2):
                out.append((t, m['id']))
    return out


def calibrate(version='v1'):
    P = hv_pairs(CAL_DAYS)
    print(f'{len(P)} same-time beacon/Helioviewer pairs', flush=True)
    yy, xx = np.mgrid[:512, :512]
    rr = np.hypot(xx - 256, yy - 256)
    ring = (rr > 50) & (rr < 220)
    # Geometry from the FITS header only (CRPIX/CDELT/CROTA/RSUN). A grid search + phase correlation on
    # zero-filled outside-field images wrapped to +-245 px shifts on the first attempt (2026-10-19).
    a, ds, dx, dy = 0.0, 1.0, 0.0, 0.0
    for t, hid in P[::max(1, len(P) // 6)][:6]:
        hv = ti.native_panel(hid)
        w = raw_panel(t); w = np.nan_to_num(w, nan=float(np.nanmedian(w)))
        print(f'  {t} header geometry: band-pass corr with Helioviewer {np.corrcoef(_bandpass(hv)[ring], _bandpass(w)[ring])[0, 1]:.3f}', flush=True)
    raws = [raw_panel(t, a, ds, dx, dy) for t, _ in P]
    lo, hi = [float(np.nanpercentile(np.stack(raws), q)) for q in (0.5, 99.9)]
    hv_st = np.array([ti.native_panel(h) for _, h in P])
    so_st = np.array([to_u8(r, lo, hi) for r in raws])
    valid = (np.median(hv_st, 0) > 3) & (np.median(so_st, 0) > 3)
    rb = np.digitize(rr, R_BINS) - 1
    rbf = rr / (R_BINS[1] - R_BINS[0]) - 0.5
    lut = np.zeros((len(R_BINS), 256), np.float32)
    if version == 'v2':
        return _calibrate_v2(P, a, ds, dx, dy, lo, hi, hv_st, so_st, rr, rb)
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
    mm = np.broadcast_to(valid, mapped.shape)
    corr = np.corrcoef(mapped[mm], hv_st[mm])[0, 1]
    np.savez(CAL, ang=a, scale=ds, dx=dx, dy=dy, lo=lo, hi=hi, lut=lut, valid=valid, n_pairs=len(P))
    print(f'geometry: extra angle {a:+.2f} scale {ds:.3f} shift ({dx:+.1f},{dy:+.1f}); stretch log10 DN/s [{lo:.3f}, {hi:.3f}]; '
          f'mapped vs Helioviewer corr {corr:.3f}, MAE {np.abs(mapped[mm].astype(float) - hv_st[mm]).mean():.1f}')


def _calibrate_v2(P, a, ds, dx, dy, lo, hi, hv_st, so_st, rr, rb):
    # v2 (2026-10-19, audit 9w): output = dark Helioviewer baseline at that radius + median structure excess.
    # v1 filled with the mean brightness per radius (glow round the occulter, +30 levels) and zeroed the
    # pixels the beacon frame has no data for (two fixed black blotches); v2 inpaints those instead.
    field = np.median(hv_st, 0) > 3
    beacon_ok = np.median(so_st, 0) > 3
    hole = field & ~beacon_ok
    nb = len(R_BINS)
    base = np.zeros(nb, np.float32)
    lut = np.zeros((nb, 256), np.float32)
    for b in range(nb):
        m = field & beacon_ok & (rb == b)
        if not m.any():
            continue
        y = hv_st[:, m].ravel().astype(np.float32)
        base[b] = np.percentile(y, 20)
        x = so_st[:, m].ravel()
        d = np.clip(y - base[b], 0, None)
        order = np.argsort(x, kind='stable')
        xs, dd = x[order], d[order]
        edges = np.searchsorted(xs, np.arange(257))
        med = np.full(256, np.nan, np.float32)
        cnt = np.diff(edges).astype(np.float64)
        for v in range(256):
            if cnt[v] >= 20:
                med[v] = np.median(dd[edges[v]:edges[v + 1]])
        have = ~np.isnan(med)
        if have.sum() >= 2:
            xs_h = np.flatnonzero(have)
            lut[b] = np.interp(np.arange(256), xs_h, _isotonic(med[have], cnt[have]))
    cal = dict(ang=a, scale=ds, dx=dx, dy=dy, lo=lo, hi=hi, lut=lut, base=base, field=field, hole=hole,
               valid=field, n_pairs=len(P), version='v2')
    np.savez(CALS['v2'], **cal)
    rbf = rr / (R_BINS[1] - R_BINS[0]) - 0.5
    mapped = np.array([_apply_v2(x, rbf, cal) for x in so_st])
    mm = np.broadcast_to(field, mapped.shape)
    print(f'v2: mapped vs Helioviewer corr {np.corrcoef(mapped[mm], hv_st[mm])[0, 1]:.3f}, '
          f'MAE {np.abs(mapped[mm].astype(float) - hv_st[mm]).mean():.1f}; inpainted hole px {int(hole.sum())}')


def _isotonic(y, w):
    # Weighted pool-adjacent-violators: monotone non-decreasing fit. v1's maximum.accumulate dragged one
    # bright low-input median across the whole row (inner ring stuck at 121, the occulter glow).
    vals, wts, sizes = [], [], []
    for yi, wi in zip(y.astype(np.float64), w.astype(np.float64)):
        vals.append(yi); wts.append(wi); sizes.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, s2 = vals.pop(), wts.pop(), sizes.pop()
            v1, w1, s1 = vals.pop(), wts.pop(), sizes.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); sizes.append(s1 + s2)
    return np.repeat(vals, sizes).astype(np.float32)


def _apply_v2(u, rbf, cal):
    nb = len(R_BINS) - 1
    f = np.clip(rbf, 0, nb)
    b0 = np.floor(f).astype(int)
    b1 = np.minimum(b0 + 1, nb)
    w = (f - b0).astype(np.float32)
    base = (1 - w) * cal['base'][b0] + w * cal['base'][b1]
    ex = (1 - w) * cal['lut'][b0, u] + w * cal['lut'][b1, u]
    out = np.where(cal['field'], np.clip(np.rint(base + ex), 0, 255), 0).astype(np.uint8)
    if cal['hole'].any():
        out = cv2.inpaint(out, cal['hole'].astype(np.uint8), 5, cv2.INPAINT_TELEA)
        out[~cal['field']] = 0
    return out


def _crota(t):
    from astropy.io import fits
    with fits.open(fits_path(t)) as h:
        return float(h[0].header['CROTA'])


_cals = {}


def mapped_panel(t, version=None):
    version = version or LUT_VERSION
    if version not in _cals:
        c = dict(np.load(CALS[version]))
        yy, xx = np.mgrid[:512, :512]
        c['rbf'] = np.hypot(xx - 256, yy - 256) / (R_BINS[1] - R_BINS[0]) - 0.5
        _cals[version] = c
    c = _cals[version]
    u = to_u8(raw_panel(t, float(c['ang']), float(c['scale']), float(c['dx']), float(c['dy'])), float(c['lo']), float(c['hi']))
    if version == 'v2':
        return _apply_v2(u, c['rbf'], c)
    return apply_map(u, c['rbf'], c['valid'], c['lut'])


SMOOTH_N, SMOOTH_SIGMA = 1, 0.0     # 9o: smoothing does not help (texture problem), kept at no smoothing
_chain = {}


def chain(t):
    if t not in _chain:
        from astropy.io import fits
        h = fits.getheader(fits_path(t))
        _chain[t] = 2 if float(h['DATAAVG']) / float(h['BIASMEAN']) > 1.9 else 1
    return _chain[t]


def smoothed(t, n=None, sigma=None):
    n = SMOOTH_N if n is None else n
    sigma = SMOOTH_SIGMA if sigma is None else sigma
    L = [x for x in frames_between(t - timedelta(minutes=40), t) if x <= t and chain(x) == chain(t)][-n:]
    if t not in L or len(L) < n:
        return None, L
    stack = np.stack([mapped_panel(x).astype(np.float32) for x in L])
    valid = (stack > 0).all(0)
    m = stack.mean(0)
    if sigma > 0:
        w = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
        m = cv2.GaussianBlur(m * valid, (0, 0), sigma) / np.maximum(w, 1e-3)
    return np.where(valid, np.clip(np.rint(m), 0, 255), 0).astype(np.uint8), L


def beacon_pair(t, n=None, sigma=None):
    cur, L = smoothed(t, n, sigma)
    if cur is None:
        return None
    prevs = [x for x in frames_between(L[0] - timedelta(minutes=40), L[0] - timedelta(minutes=5)) if chain(x) == chain(t)]
    if not prevs:
        return None
    prev, _ = smoothed(max(prevs), n, sigma)
    if prev is None or not ti.frames_compatible(cur, prev):
        return None
    return cur, prev


def stereo_pair(t_c2, max_off=20):
    L = frames_between(t_c2 - timedelta(hours=1), t_c2 + timedelta(minutes=max_off))
    cur = min(L, key=lambda x: abs(x - t_c2), default=None)
    if cur is None or abs(cur - t_c2) > timedelta(minutes=max_off):
        return None
    p = beacon_pair(cur)
    return None if p is None else (p[0], p[1], cur)


def accept(days=TEST_DAYS, n=None, sigma=None, tag='', pipe=None, write=True, beacon_model=None):
    from cme.cme_pipeline import CMEAutomationPipeline
    if pipe is None:
        with contextlib.redirect_stdout(io.StringIO()):
            pipe = CMEAutomationPipeline(enable_gcs=False)
    pipe_b = pipe
    if beacon_model:
        import copy, torch
        from trainmodel.train_cme_model import UNetCMESegmenter
        pipe_b = copy.copy(pipe)
        ck = torch.load(beacon_model, map_location=pipe.device, weights_only=False)
        if ck.get('beacon_rendering', {}).get('proc_version') != PROC_VERSION:
            raise RuntimeError(f'{beacon_model} was trained on another beacon rendering ({ck.get("beacon_rendering")})')
        if ck['beacon_rendering'].get('lut', 'v1') != LUT_VERSION:
            raise RuntimeError(f'{beacon_model} expects LUT {ck["beacon_rendering"].get("lut", "v1")}, rendering is {LUT_VERSION} (set CME_BEACON_RENDER)')
        pipe_b.model_stereo = UNetCMESegmenter(num_classes=3).to(pipe.device)
        pipe_b.model_stereo.load_state_dict(ck['model_state_dict']); pipe_b.model_stereo.eval()
    out = 'data/stereo_beacon_fits/accept' + tag
    os.makedirs(out, exist_ok=True)
    blank = np.zeros((512, 512), np.uint8)
    rows = []
    for t, hid in hv_pairs(days):
        try:
            cur_h = ti.native_panel(hid)
            ph, _ = ti.previous_image(ti.SOURCE_COR2A, t, cur_h)
            if ph is not None:
                ti.native_panel(ph['id'])
        except (RuntimeError, OSError) as e:   # undecodable Helioviewer reference frame: skip, logged
            print(f'SKIP {t} helioviewer: {e}', flush=True)
            continue
        bp = beacon_pair(t, n, sigma)
        if ph is None or bp is None:
            continue
        cb, pb = bp
        masks = {}
        for name, (c, p) in {'hv': (cur_h, ti.native_panel(ph['id'])), 'beacon': (cb, pb)}.items():
            path = os.path.join(out, f'{name}_{t:%Y%m%d_%H%M%S}_d4c2A_temporal.png')
            ti.save_composite(path, ti.build_input(c, blank, p, blank))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    r = (pipe_b if name == 'beacon' else pipe).process_image(path, save_overlay=False, return_visuals=True)
            except OSError as e:          # 2026-10-19: one truncated composite read; skip, never silently
                print(f'SKIP {t} {name}: {e}', flush=True)
                break
            masks[name] = np.isin(r['mask'][:, :512], [1, 2])
        if len(masks) < 2:
            continue
        a, b = masks['hv'], masks['beacon']
        den = a.sum() + b.sum()
        rows.append({'time': f'{t}', 'px_hv': int(a.sum()), 'px_beacon': int(b.sum()),
                     'dice': round(float(2 * (a & b).sum() / den), 3) if den else 1.0})
        print(rows[-1], flush=True)
    det = lambda px: px >= 2000
    both = [r for r in rows if det(r['px_hv']) and det(r['px_beacon'])]
    big = [r for r in rows if r['px_hv'] >= 5000]
    s = {'frames': len(rows), 'hv_detections': sum(det(r['px_hv']) for r in rows),
         'detect_agree': sum(det(r['px_hv']) == det(r['px_beacon']) for r in rows),
         'extra_detect_on_hv_quiet': sum(det(r['px_beacon']) and not det(r['px_hv']) for r in rows),
         'missed': sum(det(r['px_hv']) and not det(r['px_beacon']) for r in rows),
         'median_area_ratio_both_detect': round(float(np.median([r['px_beacon'] / r['px_hv'] for r in both])), 3) if both else None,
         'mean_dice_hv_ge_5000': round(float(np.mean([r['dice'] for r in big])), 3) if big else None,
         'n_hv_ge_5000': len(big)}
    s['pass'] = {'extra_le_1': s['extra_detect_on_hv_quiet'] <= 1,
                 'area_ratio_0.7_1.4': s['median_area_ratio_both_detect'] is not None and 0.7 <= s['median_area_ratio_both_detect'] <= 1.4,
                 'dice_big_ge_0.60': s['mean_dice_hv_ge_5000'] is not None and s['mean_dice_hv_ge_5000'] >= 0.60}
    s['config'] = {'beacon_model': beacon_model, 'n': SMOOTH_N if n is None else n, 'sigma': SMOOTH_SIGMA if sigma is None else sigma,
                   'days': [f'{d:%Y-%m-%d}' for d in days]}
    if write:
        name = 'reports/stereo_beacon_fits_acceptance.json' if LUT_VERSION == 'v1' else f'reports/stereo_beacon_fits_acceptance_{LUT_VERSION}.json'
        json.dump({'summary': s, 'rows': rows}, open(name, 'w'), indent=1)
    print(json.dumps(s, indent=1))
    return s


def select():
    from cme.cme_pipeline import CMEAutomationPipeline
    with contextlib.redirect_stdout(io.StringIO()):
        pipe = CMEAutomationPipeline(enable_gcs=False)
    path = 'reports/stereo_beacon_smoothing_selection.json'
    res = json.load(open(path)) if os.path.exists(path) else {}
    for n, sigma in ((1, 0.0), (1, 2.0), (2, 2.0), (3, 2.0), (2, 4.0), (3, 4.0)):
        key = f'n{n}_s{sigma}'
        if key in res:
            continue
        s = accept(CAL_DAYS, n, sigma, tag=f'_sel_{key}', pipe=pipe, write=False)
        res[key] = s
        json.dump(res, open(path, 'w'), indent=1)      # resumable
    for k, s in res.items():
        print(k, 'extra', s['extra_detect_on_hv_quiet'], 'missed', s['missed'], 'area', s['median_area_ratio_both_detect'],
              'dice_big', s['mean_dice_hv_ge_5000'], 'frames', s['frames'])


def live(hours, out):
    import soho_c2_source as sc
    now = datetime.utcnow()
    t0 = now - timedelta(hours=hours)
    os.makedirs(out, exist_ok=True)
    exp, c2_times = {}, []
    d = datetime.combine(t0.date(), datetime.min.time())
    while d <= now:
        try:
            c2_times += [t for t in sc.day_list(f'{d:%Y%m%d}') if t >= t0]
        except Exception:
            pass
        d += timedelta(days=1)
    for t in c2_times:
        comp, p = sc.composite(t)
        if comp is None or ti.seam_artifact_score(comp) >= ti.SEAM_ARTIFACT_MAX:
            continue
        sp = stereo_pair(t)
        note = 'STEREO blank (no beacon frame within 20 min)'
        if sp is not None:
            comp[:, :512] = ti.build_panel_channels(sp[0], sp[1])
            note = f'STEREO beacon {sp[2]:%H:%M:%S} (low-res, STEREO model cme_unet_stereo_beacon.pth)'
        name = f'live_{t:%Y%m%d_%H%M%S}_d4c2A_temporal.png'
        ti.save_composite(os.path.join(out, name), comp)
        exp[name] = {'expected_mode': 'Any', 'filename_label': 'live', 'expect_cme': False,
                     'desc': f'LIVE SOHO C2 {t:%Y-%m-%d %H:%M} UTC | {note} | no label'}
        print(name, '|', note, flush=True)
    last_c2 = max(c2_times, default=t0)
    blank = np.zeros((512, 512), np.uint8)
    for t in frames_between(last_c2 + timedelta(minutes=1), now):
        bp = beacon_pair(t)
        if bp is None:
            continue
        a, b = bp
        comp = ti.build_input(a, blank, b, blank)
        name = f'live_{t:%Y%m%d_%H%M%S}_stereo_only_d4c2A_temporal.png'
        ti.save_composite(os.path.join(out, name), comp)
        exp[name] = {'expected_mode': 'Any', 'filename_label': 'live', 'expect_cme': False,
                     'desc': f'LIVE STEREO-only beacon {t:%Y-%m-%d %H:%M} UTC, model cme_unet_stereo_beacon.pth (newer than the newest C2 frame '
                             f'{last_c2:%H:%M}; LASCO blank, no Halo/alert authority) | no label'}
        print(name, flush=True)
    json.dump({'frames': exp}, open(os.path.join(out, 'expected_modes.json'), 'w'), indent=1)
    print(f'{len(exp)} frames -> {out}; newest C2 {last_c2:%Y-%m-%d %H:%M} UTC, now {now:%Y-%m-%d %H:%M} UTC')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['calibrate', 'select', 'accept', 'live'])
    ap.add_argument('--hours', type=float, default=12)
    ap.add_argument('--out', default='data/gui_live_now')
    ap.add_argument('--beacon-model', default=None)
    ap.add_argument('--render', choices=['v1', 'v2'], default=None, help='calibrate: which rendering to fit (required, v1 is frozen)')
    a = ap.parse_args()
    {'calibrate': lambda: calibrate(a.render) if a.render else sys.exit('calibrate needs --render (v1 is frozen for cme_unet_stereo_beacon.pth)'), 'select': select, 'accept': lambda: accept(tag='_9p' if a.beacon_model else '', beacon_model=a.beacon_model), 'live': lambda: live(a.hours, a.out)}[a.cmd]()
