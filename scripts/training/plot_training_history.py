import argparse, json, os, re

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID, SURFACE = '#0b0b0b', '#6b6a65', '#e4e3df', '#fcfcfb'
GATE = 0.80


def _style(ax, title, ylabel):
    from matplotlib.ticker import MaxNLocator
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc='left', fontsize=11, color=INK, pad=8)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.set_xlabel('epoch', color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _series(ax, ep, ys, label, color, marker, fmt='{:.3f}'):
    pts = [(e, y) for e, y in zip(ep, ys) if y is not None]
    if not pts:
        return
    x, y = zip(*pts)
    ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=5, label=label, solid_capstyle='round')
    ax.annotate(fmt.format(y[-1]), (x[-1], y[-1]), xytext=(6, 0), textcoords='offset points',
                va='center', fontsize=8, color=INK)


F3, F4, F2 = '{:.3f}', '{:.4f}', '{:.2f}'
# (title, y label, [(key, legend, colour, marker, end-label format)], gate line, log y)
PANELS = [
    ('Loss', 'loss', [('train_loss', 'train', BLUE, 'o', F4), ('val_loss', 'valid', ORANGE, 's', F4)], False, False),
    ('CME Dice: train vs valid (gate)', 'Dice', [('train_cme_dice', 'train', BLUE, 'o', F3),
     ('val_cme_dice', 'valid (gate)', ORANGE, 's', F3), ('heldout_cme_dice', 'held-out new days', AQUA, '^', F3)], True, False),
    ('Generalization gap (train - valid Dice)', 'Dice gap', [('generalization_gap_dice', 'gap', BLUE, 'o', F3)], False, False),
    ('Per-instrument Dice (valid, mean per frame)', 'Dice', [('val_cme_dice', 'CME', BLUE, 'o', F3),
     ('val_lasco_dice', 'LASCO C2', ORANGE, 's', F3), ('val_stereo_dice', 'STEREO COR2', AQUA, '^', F3)], True, False),
    ('IoU (valid, pooled pixels)', 'IoU', [('val_iou', 'CME', BLUE, 'o', F3),
     ('val_lasco_iou', 'LASCO C2', ORANGE, 's', F3), ('val_stereo_iou', 'STEREO COR2', AQUA, '^', F3)], False, False),
    ('mIoU (3 classes incl. background)', 'mIoU', [('val_miou', 'mIoU', BLUE, 'o', F3)], False, False),
    ('Precision / recall / F1 (CME pixels)', 'score', [('val_precision', 'precision', BLUE, 'o', F3),
     ('val_recall', 'recall', ORANGE, 's', F3), ('val_f1_pooled', 'F1 (pooled)', AQUA, '^', F3)], False, False),
    ('Specificity / balanced accuracy / pixel acc.', 'score', [('val_specificity', 'specificity', BLUE, 'o', F4),
     ('val_balanced_acc', 'balanced acc', ORANGE, 's', F4), ('val_pixel_acc', 'pixel acc', AQUA, '^', F4)], False, False),
    ('MCC / Cohen kappa', 'score', [('val_mcc', 'MCC', BLUE, 'o', F3), ('val_kappa', 'kappa', ORANGE, 's', F3)], False, False),
    ('ROC-AUC / average precision of P(CME)', 'area', [('val_roc_auc', 'ROC-AUC', BLUE, 'o', F4),
     ('val_avg_precision', 'AP (PR-AUC)', ORANGE, 's', F4)], False, False),
    ('Calibration (lower is better)', 'error', [('val_ece', 'ECE', BLUE, 'o', F4), ('val_brier', 'Brier', ORANGE, 's', F4)], False, False),
    ('HD95 boundary error (lower is better)', 'solar radii', [('val_lasco_hd95_rs', 'LASCO C2', ORANGE, 's', F2),
     ('val_stereo_hd95_rs', 'STEREO COR2', AQUA, '^', F2)], False, False),
    ('Frame detection skill, LASCO panel', 'score', [('val_lasco_det_pod', 'POD', BLUE, 'o', F3),
     ('val_lasco_det_far', 'FAR', ORANGE, 's', F3), ('val_lasco_det_csi', 'CSI', AQUA, '^', F3)], False, False),
    ('Learning rate', 'LR', [('lr', 'learning rate', BLUE, 'o', '{:.1e}')], False, True),
    ('Gradient norm (mean per step)', 'L2 norm', [('grad_norm_mean', 'mean', BLUE, 'o', F2)], False, False),
]


def plot_history(history, out_png, title=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h = sorted(history, key=lambda r: r['epoch'])
    if not h:
        return
    ep = [r['epoch'] for r in h]
    g = lambda k: [r.get(k) for r in h]
    best = max(h, key=lambda r: r.get('select_cme_dice') or r.get('val_cme_dice') or 0)
    fig, axes = plt.subplots(4, 4, figsize=(22, 18), facecolor=SURFACE)
    fig.suptitle(title or 'Training history', x=0.01, ha='left', fontsize=15, color=INK)
    for ax, (ptitle, ylabel, series, gate, log) in zip(axes.flat, PANELS):
        _style(ax, ptitle, ylabel)
        for key, label, color, marker, fmt in series:
            _series(ax, ep, g(key), label, color, marker, fmt)
        handles = ax.get_legend_handles_labels()[0]
        if not handles:
            ax.text(0.5, 0.5, 'not recorded in this run', ha='center', va='center', fontsize=10,
                    color=MUTED, transform=ax.transAxes)
            continue
        if gate:
            ax.axhline(GATE, color=MUTED, linewidth=1, linestyle='--')
            ax.annotate(f'gate {GATE:.2f}', (ep[0], GATE), xytext=(0, 4), textcoords='offset points',
                        fontsize=8, color=MUTED)
        if log:
            ax.set_yscale('log')
        ax.axvline(best['epoch'], color=MUTED, linewidth=1, linestyle=':')
        if len(handles) > 1:
            ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc='best')

    ax = axes.flat[-1]; ax.axis('off')
    f4 = lambda v: '-' if v is None else f'{v:.4f}'
    hd = lambda v: '-' if v is None else f'{v:.2f} Rs'
    rows = [('best epoch' + (' (valid+held-out)' if best.get('select_cme_dice') is not None else ' (gate Dice)'), f"{best['epoch']} of {len(h)}"),
            ('CME Dice (gate)', f"{f4(best.get('val_cme_dice'))} +- {f4(best.get('val_cme_dice_std'))}"),
            ('LASCO / STEREO Dice', f"{f4(best.get('val_lasco_dice'))} / {f4(best.get('val_stereo_dice'))}"),
            ('IoU / mIoU', f"{f4(best.get('val_iou'))} / {f4(best.get('val_miou'))}"),
            ('precision / recall', f"{f4(best.get('val_precision'))} / {f4(best.get('val_recall'))}"),
            ('MCC / kappa', f"{f4(best.get('val_mcc'))} / {f4(best.get('val_kappa'))}"),
            ('ROC-AUC / AP', f"{f4(best.get('val_roc_auc'))} / {f4(best.get('val_avg_precision'))}"),
            ('ECE / Brier', f"{f4(best.get('val_ece'))} / {f4(best.get('val_brier'))}"),
            ('HD95 LASCO / STEREO', f"{hd(best.get('val_lasco_hd95_rs'))} / {hd(best.get('val_stereo_hd95_rs'))}"),
            ('train / valid loss', f"{f4(best.get('train_loss'))} / {f4(best.get('val_loss'))}"),
            ('gate (Dice >= 0.80)', 'PASS' if (best.get('val_cme_dice') or 0) >= GATE else 'not reached')]
    ax.text(0.0, 1.0, 'Best epoch summary', fontsize=12, color=INK, va='top', transform=ax.transAxes)
    for i, (k, v) in enumerate(rows):
        y = 0.90 - i * 0.08
        ax.text(0.0, y, k, fontsize=9.5, color=MUTED, va='top', transform=ax.transAxes)
        ax.text(0.50, y, v, fontsize=9.5, color=INK, va='top', transform=ax.transAxes)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    tmp = out_png + '.tmp.png'
    fig.savefig(tmp, dpi=110, facecolor=SURFACE)
    plt.close(fig)
    os.replace(tmp, out_png)


EPOCH_RE = re.compile(r'Epoch (\d+)/\d+ \[[\d.]+s\] LR=([\d.e+-]+) - Train: ([\d.]+) \| Val: ([\d.]+) \| CME Dice \(Limb\): ([\d.]+)')


def history_from_log(path):
    text = open(path, encoding='utf-8', errors='ignore').read().replace('\r', '\n')
    h = {}
    for m in EPOCH_RE.finditer(text):
        h[int(m.group(1))] = {'epoch': int(m.group(1)), 'lr': float(m.group(2)), 'train_loss': float(m.group(3)),
                              'val_loss': float(m.group(4)), 'val_cme_dice': float(m.group(5))}
    return [h[k] for k in sorted(h)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--history')
    ap.add_argument('--log')
    ap.add_argument('--out')
    ap.add_argument('--title')
    a = ap.parse_args()
    hist = json.load(open(a.history))['epochs'] if a.history else history_from_log(a.log)
    out = a.out or (a.history or a.log).rsplit('.', 1)[0] + '_curves.png'
    plot_history(hist, out, a.title)
    print(f'{len(hist)} epochs -> {out}')
