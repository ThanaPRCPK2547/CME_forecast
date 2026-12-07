import numpy as np
import torch

IGNORE_INDEX = 255
PX_PER_RS = {'stereo': 512 / 30.0, 'lasco': 512 / 12.8}
MIN_DETECT_PX = 150          # Rule 9 small-island size
N_PROB_BINS = 1000
MIN_NEG_PANELS = 5
N_ECE_BINS = 15
_trapz = getattr(np, 'trapezoid', None) or np.trapz


def _safe(a, b):
    return float(a) / float(b) if b else None


def _surface_distances(pred, gt):
    from scipy.ndimage import binary_erosion, distance_transform_edt
    bp = pred & ~binary_erosion(pred)
    bg = gt & ~binary_erosion(gt)
    d_to_gt = distance_transform_edt(~bg)[bp]
    d_to_pred = distance_transform_edt(~bp)[bg]
    return np.concatenate([d_to_gt, d_to_pred])


class SegMetrics:
    def __init__(self, full=True, num_classes=3):
        self.full, self.nc = full, num_classes
        self.cm = torch.zeros(num_classes, num_classes, dtype=torch.float64)
        self.img = {'cme_dice': [], 'lasco_dice': [], 'stereo_dice': []}
        self.dist = {'stereo_hd95': [], 'lasco_hd95': [], 'stereo_assd': [], 'lasco_assd': []}
        self.det = {p: {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0} for p in ('stereo', 'lasco')}
        self.hist_pos = torch.zeros(N_PROB_BINS, dtype=torch.float64)
        self.hist_neg = torch.zeros(N_PROB_BINS, dtype=torch.float64)
        self.brier_sum = 0.0
        self.per_image = []          # (name, cme_dice, lasco_dice, stereo_dice) for the final figure

    @torch.no_grad()
    def update(self, logits, masks, names=None):
        preds = logits.argmax(1)
        known = masks != IGNORE_INDEX
        t = masks.clone(); t[~known] = 0
        idx = (t[known] * self.nc + preds[known]).long()
        self.cm += torch.bincount(idx, minlength=self.nc ** 2).reshape(self.nc, self.nc).double().cpu()
        if self.full:
            p_cme = (torch.softmax(logits.float(), 1)[:, 1:].sum(1))[known]
            y = ((t == 1) | (t == 2))[known]
            b = (p_cme * N_PROB_BINS).long().clamp_(0, N_PROB_BINS - 1)
            self.hist_pos += torch.bincount(b[y], minlength=N_PROB_BINS).double().cpu()
            self.hist_neg += torch.bincount(b[~y], minlength=N_PROB_BINS).double().cpu()
            self.brier_sum += float(((p_cme - y.float()) ** 2).sum())
        W = masks.shape[-1]
        for i in range(preds.shape[0]):
            p, g, k = preds[i], masks[i], known[i]
            pc, gc = ((p == 1) | (p == 2)), ((g == 1) | (g == 2))
            den = int(pc.sum() + gc.sum())
            d_cme = 2.0 * int((pc & gc).sum()) / den if den else 1.0   # same as calculate_cme_dice
            row = [d_cme]
            self.img['cme_dice'].append(d_cme)
            for cls, key in ((1, 'lasco_dice'), (2, 'stereo_dice')):
                a, c = (p == cls) & k, (g == cls)
                den = int(a.sum() + c.sum())
                v = 2.0 * int((a & c).sum()) / den if den else 1.0
                self.img[key].append(v); row.append(v)
            if names is not None:
                self.per_image.append((names[i], *row))
            for panel, sl in (('stereo', slice(0, W // 2)), ('lasco', slice(W // 2, W))):
                pp = (pc & k)[:, sl].cpu().numpy(); gg = gc[:, sl].cpu().numpy()
                if not k[:, sl].any():
                    continue          # whole panel unknown (undrawn STEREO half)
                hp, hg = pp.sum() >= MIN_DETECT_PX, gg.sum() >= MIN_DETECT_PX
                self.det[panel]['tp' if hp and hg else 'fp' if hp else 'fn' if hg else 'tn'] += 1
                if self.full and pp.any() and gg.any():
                    d = _surface_distances(pp, gg) / PX_PER_RS[panel]
                    self.dist[f'{panel}_hd95'].append(float(np.percentile(d, 95)))
                    self.dist[f'{panel}_assd'].append(float(d.mean()))

    def curves(self):
        pos, neg = self.hist_pos.numpy(), self.hist_neg.numpy()
        P, N = pos.sum(), neg.sum()
        if not P or not N:
            return None
        tp = np.cumsum(pos[::-1]); fp = np.cumsum(neg[::-1])           # thresholds from 1 down to 0
        tpr, fpr = tp / P, fp / N
        prec = tp / np.maximum(tp + fp, 1)
        centers = (np.arange(N_PROB_BINS) + 0.5) / N_PROB_BINS
        e = np.linspace(0, 1, N_ECE_BINS + 1)
        rel = []
        for lo, hi in zip(e[:-1], e[1:]):
            m = (centers >= lo) & (centers < hi)
            n = pos[m].sum() + neg[m].sum()
            if n:
                conf = (centers[m] * (pos[m] + neg[m])).sum() / n
                rel.append((float(conf), float(pos[m].sum() / n), float(n)))
        return {'fpr': np.r_[0, fpr], 'tpr': np.r_[0, tpr], 'recall': tpr, 'precision': prec,
                'reliability': rel, 'pos_rate': P / (P + N)}

    def result(self, prefix=''):
        cm = self.cm.numpy(); n = cm.sum()
        r = {}
        tpk = np.diag(cm); fpk = cm.sum(0) - tpk; fnk = cm.sum(1) - tpk
        names = {0: 'background', 1: 'lasco', 2: 'stereo'}
        ious = []
        for c in range(self.nc):
            iou = _safe(tpk[c], tpk[c] + fpk[c] + fnk[c])
            if c:
                r[f'{names[c]}_iou'] = iou
                r[f'{names[c]}_precision'] = _safe(tpk[c], tpk[c] + fpk[c])
                r[f'{names[c]}_recall'] = _safe(tpk[c], tpk[c] + fnk[c])
                r[f'{names[c]}_f1'] = _safe(2 * tpk[c], 2 * tpk[c] + fpk[c] + fnk[c])
            if iou is not None:
                ious.append(iou)
        r['miou'] = float(np.mean(ious)) if ious else None
        # CME vs background (classes 1 and 2 merged)
        tp = cm[1:, 1:].sum(); fp = cm[0, 1:].sum(); fn = cm[1:, 0].sum(); tn = cm[0, 0]
        r['iou'] = _safe(tp, tp + fp + fn)
        r['precision'] = _safe(tp, tp + fp)
        r['recall'] = _safe(tp, tp + fn)
        r['specificity'] = _safe(tn, tn + fp)
        r['f1_pooled'] = _safe(2 * tp, 2 * tp + fp + fn)
        r['balanced_acc'] = (r['recall'] + r['specificity']) / 2 if None not in (r['recall'], r['specificity']) else None
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        r['mcc'] = _safe(tp * tn - fp * fn, den)
        r['pixel_acc'] = _safe(tpk.sum(), n)
        pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2 if n else 0
        r['kappa'] = _safe(r['pixel_acc'] - pe, 1 - pe) if r['pixel_acc'] is not None else None
        for k, v in self.img.items():
            r[k] = float(np.mean(v)) if v else None
            r[f'{k}_std'] = float(np.std(v)) if v else None
        if self.full:
            for k, v in self.dist.items():
                r[f'{k}_rs'] = float(np.mean(v)) if v else None
                r[f'{k}_rs_median'] = float(np.median(v)) if v else None
            c = self.curves()
            if c:
                r["roc_auc"] = float(_trapz(c['tpr'], c['fpr']))
                rec = np.r_[0, c['recall']]
                r['avg_precision'] = float(np.sum(np.diff(rec) * c['precision']))
                tot = sum(x[2] for x in c['reliability'])
                r['ece'] = float(sum(x[2] * abs(x[0] - x[1]) for x in c['reliability']) / tot)
            r['brier'] = self.brier_sum / n if n else None
        for panel, d in self.det.items():
            a, b, cc, dd = d['tp'], d['fp'], d['fn'], d['tn']
            r[f'{panel}_det_pod'] = _safe(a, a + cc)
            r[f'{panel}_det_far'] = _safe(b, a + b)
            r[f'{panel}_det_csi'] = _safe(a, a + b + cc)
            if b + dd >= MIN_NEG_PANELS:   # POFD/TSS/HSS are meaningless with almost no CME-free panels
                pofd = _safe(b, b + dd)
                r[f'{panel}_det_pofd'] = pofd
                r[f'{panel}_det_tss'] = r[f'{panel}_det_pod'] - pofd if r[f'{panel}_det_pod'] is not None else None
                hd = (a + cc) * (cc + dd) + (a + b) * (b + dd)
                r[f'{panel}_det_hss'] = _safe(2 * (a * dd - b * cc), hd)
            r[f'{panel}_det_counts'] = d.copy()
        return {prefix + k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
