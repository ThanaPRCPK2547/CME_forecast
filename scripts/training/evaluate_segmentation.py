import argparse, json, os, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from seg_metrics import SegMetrics
from plot_training_history import BLUE, ORANGE, AQUA, INK, MUTED, GRID, SURFACE, GATE, _style

N_BOOT = 2000


def bootstrap_ci(values, n=N_BOOT, seed=0):
    v = np.asarray(values, float)
    if len(v) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


@torch.no_grad()
def evaluate(checkpoint, data_dir, split='valid', batch_size=2, device=None):
    from trainmodel import dataset_prep
    from trainmodel.train_cme_model import UNetCMESegmenter
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    dataset_prep.set_temporal_input(ck.get('input_format') == 'temporal_v1')
    ds = dataset_prep.CMESegmentationDataset(data_dir, split=split, filter_empty_cme=False, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model = UNetCMESegmenter(num_classes=3).to(device)
    model.load_state_dict(ck['model_state_dict']); model.eval()
    m = SegMetrics(full=True)
    for imgs, masks, names in loader:
        m.update(model(imgs.to(device)), masks.to(device), [os.path.basename(x) for x in names])
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return m


def summarise(m, checkpoint, data_dir, split):
    r = m.result()
    r['n_frames'] = len(m.img['cme_dice'])
    for k in ('cme_dice', 'lasco_dice', 'stereo_dice'):
        r[f'{k}_ci95'] = bootstrap_ci(m.img[k])
    r['confusion_matrix'] = m.cm.numpy().astype(int).tolist()   # rows = truth (bg, LASCO, STEREO), cols = prediction
    r['per_frame'] = [{'name': n, 'cme_dice': round(a, 4), 'lasco_dice': round(b, 4), 'stereo_dice': round(c, 4)}
                      for n, a, b, c in m.per_image]
    return {'checkpoint': checkpoint, 'data_dir': data_dir, 'split': split, 'metrics': r}


def plot_final(m, summary, out_png):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r = summary['metrics']
    c = m.curves()
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), facecolor=SURFACE)
    fig.suptitle(f"Final evaluation - {os.path.basename(summary['checkpoint'])} on {summary['split']} "
                 f"({r['n_frames']} frames)", x=0.01, ha='left', fontsize=14, color=INK)
    fmt = lambda v: '-' if v is None else f'{v:.3f}'

    ax = axes[0, 0]; _style(ax, f"ROC curve, P(CME) per pixel (AUC {fmt(r.get('roc_auc'))})", 'true positive rate')
    ax.set_xlabel('false positive rate', color=MUTED, fontsize=9)
    if c:
        ax.plot(c['fpr'], c['tpr'], color=BLUE, linewidth=2)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle='--')
    ax.set_xscale('symlog', linthresh=0.01); ax.set_xlim(0, 1)

    ax = axes[0, 1]; _style(ax, f"Precision-recall curve (AP {fmt(r.get('avg_precision'))})", 'precision')
    ax.set_xlabel('recall', color=MUTED, fontsize=9)
    if c:
        ax.plot(c['recall'], c['precision'], color=BLUE, linewidth=2)
        ax.axhline(c['pos_rate'], color=MUTED, linewidth=1, linestyle='--')
        ax.annotate('chance (CME pixel fraction)', (0.02, c['pos_rate']), xytext=(0, 4),
                    textcoords='offset points', fontsize=8, color=MUTED)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)

    ax = axes[0, 2]; _style(ax, f"Reliability diagram (ECE {fmt(r.get('ece'))})", 'observed CME fraction')
    ax.set_xlabel('predicted P(CME)', color=MUTED, fontsize=9)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle='--')
    if c and c['reliability']:
        conf, obs, n = zip(*c['reliability'])
        ax.plot(conf, obs, color=BLUE, linewidth=2, marker='o', markersize=6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    ax = axes[1, 0]; ax.set_facecolor(SURFACE)
    cm = np.asarray(r['confusion_matrix'], float)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    labels = ['background', 'LASCO CME', 'STEREO CME']
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9, color=INK)
    ax.set_yticks(range(3)); ax.set_yticklabels(labels, fontsize=9, color=INK)
    ax.set_xlabel('predicted', color=MUTED, fontsize=9); ax.set_ylabel('truth', color=MUTED, fontsize=9)
    ax.set_title('Confusion matrix (row-normalised, pixels)', loc='left', fontsize=11, color=INK, pad=8)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{cmn[i, j]:.3f}\n({int(cm[i, j]):,})', ha='center', va='center', fontsize=8,
                    color='white' if cmn[i, j] > 0.6 else INK)

    ax = axes[1, 1]; _style(ax, 'Per-frame Dice (dots = frames, bar = mean, whisker = 95% CI)', 'Dice')
    ax.set_xlabel('', color=MUTED)
    rng = np.random.default_rng(0)
    for x, (k, lab, col) in enumerate((('cme_dice', 'CME (gate)', BLUE), ('lasco_dice', 'LASCO C2', ORANGE),
                                        ('stereo_dice', 'STEREO COR2', AQUA))):
        v = np.asarray(m.img[k])
        ax.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=18, color=col, alpha=0.7, edgecolors='none')
        ax.hlines(v.mean(), x - 0.3, x + 0.3, color=INK, linewidth=2)
        ci = r.get(f'{k}_ci95')
        if ci:
            ax.vlines(x + 0.34, ci[0], ci[1], color=INK, linewidth=1.5)
        ax.annotate(f'{v.mean():.3f}', (x + 0.36, v.mean()), xytext=(4, 0), textcoords='offset points',
                    va='center', fontsize=8, color=INK)
    ax.axhline(GATE, color=MUTED, linewidth=1, linestyle='--')
    ax.set_xticks(range(3)); ax.set_xticklabels(['CME (gate)', 'LASCO C2', 'STEREO COR2'])
    ax.set_ylim(-0.02, 1.02)

    ax = axes[1, 2]; _style(ax, 'HD95 per frame (lower is better)', 'solar radii')
    for x, (k, lab, col) in enumerate((('lasco_hd95', 'LASCO C2', ORANGE), ('stereo_hd95', 'STEREO COR2', AQUA))):
        v = np.asarray(m.dist[k])
        if len(v):
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=18, color=col, alpha=0.7, edgecolors='none')
            ax.hlines(np.median(v), x - 0.3, x + 0.3, color=INK, linewidth=2)
            ax.annotate(f'median {np.median(v):.2f}', (x + 0.3, np.median(v)), xytext=(4, 0),
                        textcoords='offset points', va='center', fontsize=8, color=INK)
    ax.set_xticks(range(2)); ax.set_xticklabels(['LASCO C2', 'STEREO COR2']); ax.set_xlim(-0.6, 1.9)
    ax.set_xlabel('')

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tmp = out_png + '.tmp.png'
    fig.savefig(tmp, dpi=110, facecolor=SURFACE)
    plt.close(fig)
    os.replace(tmp, out_png)


def run(checkpoint, data_dir, split='valid', out_prefix=None, batch_size=2):
    m = evaluate(checkpoint, data_dir, split, batch_size)
    s = summarise(m, checkpoint, data_dir, split)
    out_prefix = out_prefix or checkpoint.replace('.pth', f'_final_eval_{split}')
    with open(out_prefix + '.json.tmp', 'w') as f:
        json.dump(s, f, indent=1)
    os.replace(out_prefix + '.json.tmp', out_prefix + '.json')
    plot_final(m, s, out_prefix + '.png')
    return s, out_prefix


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--data-dir', default='data/temporal_v1/limb')
    ap.add_argument('--split', default='valid')
    ap.add_argument('--out-prefix')
    a = ap.parse_args()
    s, p = run(a.checkpoint, a.data_dir, a.split, a.out_prefix)
    r = s['metrics']
    print(f"{r['n_frames']} frames | CME Dice {r['cme_dice']:.4f} CI95 {r['cme_dice_ci95']} | "
          f"LASCO {r['lasco_dice']:.4f} | STEREO {r['stereo_dice']:.4f} | IoU {r['iou']:.4f} | "
          f"AUC {r.get('roc_auc')} | HD95 LASCO {r.get('lasco_hd95_rs')} Rs -> {p}.png/.json")
