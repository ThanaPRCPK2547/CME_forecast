import argparse, json, os, re, sys, urllib.request
from datetime import datetime, timedelta

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from cme import temporal_input as ti

BASE = 'https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/{y}/c2/{d}/'
CACHE = 'data/soho_c2/jpg'
CAL = 'data/soho_c2/calibration.npz'
REF = 'data/operations_replay/recent_20260928/frames.jsonl'
R_BINS = np.linspace(0, 363, 34)
CAL_FROM = datetime(2026, 9, 28, 20, 0)
_lists = {}


def day_list(day):
    if day not in _lists:
        html = urllib.request.urlopen(BASE.format(y=day[:4], d=day), timeout=60).read().decode('utf-8', 'ignore')
        _lists[day] = sorted(set(re.findall(r'(\d{8}_\d{4})_c2_1024\.jpg', html)))
    return [datetime.strptime(s, '%Y%m%d_%H%M') for s in _lists[day]]


def closest_jpg(t, max_min=3):
    cands = day_list(f'{t:%Y%m%d}') + (day_list(f'{t - timedelta(days=1):%Y%m%d}') if t.hour == 0 else [])
    best = min(cands, key=lambda c: abs(c - t), default=None)
    return best if best is not None and abs(best - t) <= timedelta(minutes=max_min) else None


def jpg(t):
    path = os.path.join(CACHE, f'{t:%Y%m%d}', f'{t:%Y%m%d_%H%M}_c2_1024.jpg')
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = urllib.request.urlopen(BASE.format(y=t.year, d=f'{t:%Y%m%d}') + os.path.basename(path), timeout=60).read()
        open(path + '.part', 'wb').write(data); os.replace(path + '.part', path)
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    box = np.zeros_like(g); box[985:, :420] = 255   # burned-in timestamp (1024 px frame)
    g = cv2.inpaint(g, box, 5, cv2.INPAINT_TELEA)   # filled from the surroundings, not left as a black notch
    return cv2.resize(g, (512, 512), interpolation=cv2.INTER_AREA)


def _bandpass(a):
    a = a.astype(np.float32)
    return cv2.GaussianBlur(a, (0, 0), 1.5) - cv2.GaussianBlur(a, (0, 0), 6)


def _warp(img, ang, scale, dx, dy):
    M = cv2.getRotationMatrix2D((256, 256), ang, scale)
    M[:, 2] += (dx, dy)
    return cv2.warpAffine(img, M, (512, 512), flags=cv2.INTER_LINEAR)


def pairs():
    out = []
    for line in open(REF):
        r = json.loads(line)
        t = datetime.strptime(r['lasco_time'], '%Y-%m-%d %H:%M:%S')
        j = closest_jpg(t)
        if j is not None:
            out.append((t, r['lasco_id'], j))
    return out


def calibrate():
    # Calibrate only after the 2026-09-28 afternoon CME so `accept` scores those frames out of sample.
    P = [p for p in pairs() if p[0] >= CAL_FROM]
    print(f'{len(P)} same-time calibration pairs (from {CAL_FROM})', flush=True)
    yy, xx = np.mgrid[:512, :512]
    rr = np.hypot(xx - 256, yy - 256)
    ring = (rr > 110) & (rr < 230)
    best = []
    for t, hid, j in P[::max(1, len(P) // 6)][:6]:
        hv, so = ti.native_panel(hid), jpg(j)
        bh = _bandpass(hv)[ring]
        sc = []
        for ang in np.arange(-6, 6.01, 0.25):
            for s in (0.97, 0.985, 1.0, 1.015, 1.03):
                w = _bandpass(_warp(so, ang, s, 0, 0))
                sc.append((np.corrcoef(bh, w[ring])[0, 1], ang, s))
        c, ang, s = max(sc)
        w = _warp(so, ang, s, 0, 0)
        (dx, dy), _ = cv2.phaseCorrelate(_bandpass(w), _bandpass(hv))
        best.append((ang, s, dx, dy, c))
        print(f'  {t} angle {ang:+.2f} scale {s:.3f} shift ({dx:+.1f},{dy:+.1f}) corr {c:.3f}', flush=True)
    ang, s, dx, dy = [float(np.median([b[k] for b in best])) for k in range(4)]
    hv_stack, so_stack = [], []
    for t, hid, j in P:
        hv_stack.append(ti.native_panel(hid)); so_stack.append(_warp(jpg(j), ang, s, dx, dy))
    hv_stack, so_stack = np.array(hv_stack), np.array(so_stack)
    valid = (np.median(hv_stack, 0) > 3) & (np.median(so_stack, 0) > 3)
    rb = np.digitize(rr, R_BINS) - 1
    rbf = rr / (R_BINS[1] - R_BINS[0]) - 0.5           # fractional index at bin centres
    lut = np.zeros((len(R_BINS), 256), np.float32)
    for b in range(len(R_BINS)):
        m = valid & (rb == b)
        if not m.any():
            continue
        x = so_stack[:, m].ravel(); y = hv_stack[:, m].ravel().astype(np.float64)
        cnt = np.bincount(x, minlength=256); sm = np.bincount(x, weights=y, minlength=256)
        have = cnt >= 20
        if have.sum() < 2:
            continue
        v = np.interp(np.arange(256), np.flatnonzero(have), sm[have] / cnt[have])
        lut[b] = np.maximum.accumulate(v)            # monotone in the JPG value
    mapped = np.array([apply_map(so, rbf, valid, lut) for so in so_stack])
    m = valid[None] & np.ones_like(mapped, bool)
    corr = np.corrcoef(mapped[m].ravel(), hv_stack[m].ravel())[0, 1]
    mae = float(np.abs(mapped[m].astype(float) - hv_stack[m]).mean())
    os.makedirs(os.path.dirname(CAL), exist_ok=True)
    np.savez(CAL, ang=ang, scale=s, dx=dx, dy=dy, lut=lut, valid=valid, n_pairs=len(P))
    print(f'geometry: angle {ang:+.2f} scale {s:.3f} shift ({dx:+.1f},{dy:+.1f}); mapped vs Helioviewer corr {corr:.3f}, MAE {mae:.1f}')


def apply_map(so_warped, rb, valid, lut):
    nb = len(R_BINS) - 1
    f = np.clip(rb, 0, nb)
    b0 = np.floor(f).astype(int); b1 = np.minimum(b0 + 1, nb); w = (f - b0).astype(np.float32)
    lo, hi = lut[b0, so_warped], lut[b1, so_warped]
    hi = np.where(hi > 0, hi, lo); lo = np.where(lo > 0, lo, hi)   # empty bins take the neighbour
    out = (1 - w) * lo + w * hi
    return np.where(valid, np.clip(np.rint(out), 0, 255), 0).astype(np.uint8)


_cal = None


def mapped_panel(t):
    global _cal
    if _cal is None:
        c = np.load(CAL)
        yy, xx = np.mgrid[:512, :512]
        _cal = dict(c=c, rb=np.hypot(xx - 256, yy - 256) / (R_BINS[1] - R_BINS[0]) - 0.5)
    c = _cal['c']
    return apply_map(_warp(jpg(t), float(c['ang']), float(c['scale']), float(c['dx']), float(c['dy'])),
                     _cal['rb'], c['valid'], c['lut'])


def composite(t):
    cur = mapped_panel(t)
    for back in (12, 10, 15, 20, 25, 30, 35, 40):
        p = closest_jpg(t - timedelta(minutes=back), max_min=2)
        if p is not None and timedelta(minutes=5) <= t - p <= timedelta(minutes=40):
            prev = mapped_panel(p)
            if ti.frames_compatible(cur, prev):
                blank = np.zeros_like(cur)
                return ti.build_input(blank, cur, blank, prev), p
    return None, None


def hv_composite_blank_stereo(t):
    comp, meta = ti.fetch_operational_pair(t)
    if comp is None:
        return None
    blank = np.zeros((512, 512), np.uint8)
    comp[:, :512] = ti.build_panel_channels(blank, blank)
    return comp


def accept():
    import contextlib, io
    from cme.cme_pipeline import CMEAutomationPipeline
    from cme import cme_operations as co
    with contextlib.redirect_stdout(io.StringIO()):
        pipe = CMEAutomationPipeline(enable_gcs=False)
    out_dir = 'data/soho_c2/accept'
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for t, hid, j in pairs():
        res = {}
        for src, comp in (('hv', hv_composite_blank_stereo(t)), ('soho', composite(j)[0])):
            if comp is None:
                break
            p = os.path.join(out_dir, f'{src}_{t:%Y%m%d_%H%M%S}_d4c2A_temporal.png')
            ti.save_composite(p, comp)
            with contextlib.redirect_stdout(io.StringIO()):
                r = pipe.process_image(p, save_overlay=False, return_visuals=True)
            m = np.isin(r['mask'][:, 512:], [1, 2])
            cl = co.lasco_clusters(m) if m.sum() >= co.CLUSTER_MIN_PX else []
            res[src] = (m, cl, bool(r['params'].get('gcs_is_halo_mode')))
        if len(res) < 2:
            continue
        (mh, ch, hh), (ms, cs, hs) = res['hv'], res['soho']
        den = mh.sum() + ms.sum()
        dice = 2 * (mh & ms).sum() / den if den else 1.0
        pa = lambda c: None if not c or c[0]['pa'] == 'Halo' else float(c[0]['pa'])
        pd = None if pa(ch) is None or pa(cs) is None else abs(((pa(ch) - pa(cs)) + 180) % 360 - 180)
        rows.append({'time': f'{t}', 'in_calibration': t >= CAL_FROM, 'hv_detect': bool(ch), 'soho_detect': bool(cs), 'dice': round(float(dice), 3),
                     'pa_hv': pa(ch), 'pa_soho': pa(cs), 'pa_diff': pd, 'halo_hv': hh, 'halo_soho': hs,
                     'px_hv': int(mh.sum()), 'px_soho': int(ms.sum())})
        print(rows[-1], flush=True)
    det = [r for r in rows if r['hv_detect']]
    oos = [r for r in rows if not r['in_calibration']]
    s = {'out_of_sample_frames': len(oos), 'out_of_sample_detect_agree': sum(r['hv_detect'] == r['soho_detect'] for r in oos),
         'out_of_sample_mean_dice_on_hv_detections': round(float(np.mean([r['dice'] for r in oos if r['hv_detect']])), 3)
         if any(r['hv_detect'] for r in oos) else None,'frames': len(rows), 'detect_agree': sum(r['hv_detect'] == r['soho_detect'] for r in rows),
         'hv_detect': len(det), 'soho_detect': sum(r['soho_detect'] for r in rows),
         'soho_extra_on_hv_quiet': sum(r['soho_detect'] and not r['hv_detect'] for r in rows),
         'mean_dice_on_hv_detections': round(float(np.mean([r['dice'] for r in det])), 3) if det else None,
         'median_pa_diff': float(np.median([r['pa_diff'] for r in rows if r['pa_diff'] is not None]))
         if any(r['pa_diff'] is not None for r in rows) else None,
         'extra_halo': sum(r['halo_soho'] and not r['halo_hv'] for r in rows)}
    json.dump({'summary': s, 'rows': rows}, open('reports/soho_c2_acceptance.json', 'w'), indent=1)
    print(json.dumps(s, indent=1))


def gui(day, out, start='00:00', stop='23:59', with_stereo=False):
    if with_stereo:
        import stereo_cor2_browse as sb      # imported here: it imports this module
    os.makedirs(out, exist_ok=True)
    exp = {}
    for t in day_list(day.replace('-', '')):
        if not (start <= f'{t:%H:%M}' <= stop):
            continue
        comp, p = composite(t)
        if comp is None:
            print(f'skip {t}: no compatible previous JPG')
            continue
        if ti.seam_artifact_score(comp) >= ti.SEAM_ARTIFACT_MAX:
            print(f'skip {t}: seam/block defect')
            continue
        st_note = 'STEREO blank'
        if with_stereo:
            sp = sb.stereo_pair(t, ('d4c2A', 'n4c2A')) or sb.stereo_pair(t, ('d7c2A', 'n7c2A'))
            if sp is not None:
                cs, ps, (ts, ks) = sp
                comp[:, :512] = ti.build_panel_channels(cs, ps)
                st_note = f"STEREO COR2 {ts:%H:%M:%S} {'science' if ks[1] == '4' else 'BEACON (low-res)'} {ks}"
            else:
                st_note = 'STEREO blank (no COR2 within 20 min)'
        name = f'soho_{t:%Y%m%d_%H%M%S}_d4c2A_temporal.png'
        ti.save_composite(os.path.join(out, name), comp)
        exp[name] = {'expected_mode': 'Any', 'filename_label': 'live', 'expect_cme': False,
                     'desc': f'SOHO LASCO C2 JPG {t:%Y-%m-%d %H:%M} UTC mapped to the Helioviewer rendering '
                             f'(previous {p:%H:%M}); {st_note} | no label'}
        print(name, flush=True)
    json.dump({'frames': exp}, open(os.path.join(out, 'expected_modes.json'), 'w'), indent=1)
    print(f'{len(exp)} frames -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['calibrate', 'accept', 'gui'])
    ap.add_argument('day', nargs='?')
    ap.add_argument('--out')
    ap.add_argument('--with-stereo', action='store_true')
    a = ap.parse_args()
    {'calibrate': calibrate, 'accept': accept}.get(a.cmd, lambda: gui(a.day, a.out, with_stereo=a.with_stereo))()
