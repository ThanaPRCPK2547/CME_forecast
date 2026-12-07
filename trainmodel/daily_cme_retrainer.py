
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)


import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import time
import json
import random
import argparse
import urllib.request
import urllib.parse
from datetime import datetime, timezone, timedelta
import numpy as np
import cv2
from PIL import Image
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from trainmodel.train_cme_model import UNetCMESegmenter, CombinedLoss, calculate_cme_dice
from trainmodel.dataset_prep import get_dataloaders
from cme.cme_pipeline import CMEAutomationPipeline

GOLDEN_TRAIN_DIR = os.path.join(ROOT, "data/train")
GOLDEN_VALID_DIR = os.path.join(ROOT, "data/valid")
HALO_BENCHMARK_DIR = os.path.join(ROOT, "data/halo_dataset/images")
DAILY_INCOMING_DIR = os.path.join(ROOT, "data/daily_incoming")
DAILY_DATASET_DIR = os.path.join(ROOT, "data/daily_dataset")
CHECKPOINT_ARCHIVE_DIR = os.path.join(ROOT, "model", "backup")
AUDIT_LOG_PATH = os.path.join(ROOT, "daily_retrain_audit.json")

# Max allowed drop vs the live production baseline on the validation masks.
NON_REGRESSION_TOLERANCE = 0.01
DEFAULT_MODEL_PATH = os.path.join(ROOT, 'model', "cme_unet_best.pth")


# ---------------------------------------------------------------------------
# 1. Helioviewer Daily Data Ingestion
# ---------------------------------------------------------------------------
def fetch_daily_helioviewer_observations(hours_back=24, output_dir=DAILY_INCOMING_DIR):
    os.makedirs(output_dir, exist_ok=True)
    now_utc = datetime.now(timezone.utc)
    saved_paths = []

    # Sample timestamps across the time window (every 4 hours)
    intervals = max(1, hours_back // 4)
    print(f"[INGESTION] Querying Helioviewer API for the last {hours_back}h ({intervals} sample points)...")

    for step in range(intervals):
        sample_time = now_utc - timedelta(hours=step * 4)
        time_iso = sample_time.strftime('%Y-%m-%dT%H:%M:%SZ')

        try:
            # 1. Query STEREO-A COR2
            url_cor2 = f'https://api.helioviewer.org/v2/getClosestImage/?date={time_iso}&sourceId=29'
            req_cor2_meta = urllib.request.Request(url_cor2, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req_cor2_meta, timeout=15) as resp:
                meta_cor2 = json.loads(resp.read())
            date_cor2 = meta_cor2['date']
            date_cor2_iso = date_cor2.replace(' ', 'T') + 'Z'

            # 2. Query SOHO LASCO C2 anchored to COR2
            url_c2 = f'https://api.helioviewer.org/v2/getClosestImage/?date={date_cor2_iso}&sourceId=4'
            req_c2_meta = urllib.request.Request(url_c2, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req_c2_meta, timeout=15) as resp:
                meta_c2 = json.loads(resp.read())
            date_c2 = meta_c2['date']
            date_c2_iso = date_c2.replace(' ', 'T') + 'Z'

            # 3. Take screenshots at matched scale (imageScale=15, 512x512)
            p_cor2 = {'date': date_cor2_iso, 'imageScale': '15', 'layers': '[29,1,100]', 'x0': '0', 'y0': '0', 'width': '512', 'height': '512', 'display': 'true'}
            req_cor2 = urllib.request.Request('https://api.helioviewer.org/v2/takeScreenshot/?' + urllib.parse.urlencode(p_cor2), headers={'User-Agent': 'Mozilla/5.0'})
            raw_cor2 = urllib.request.urlopen(req_cor2, timeout=25).read()
            arr_cor2 = cv2.imdecode(np.frombuffer(raw_cor2, np.uint8), cv2.IMREAD_COLOR)

            p_c2 = {'date': date_c2_iso, 'imageScale': '15', 'layers': '[4,1,100]', 'x0': '0', 'y0': '0', 'width': '512', 'height': '512', 'display': 'true'}
            req_c2 = urllib.request.Request('https://api.helioviewer.org/v2/takeScreenshot/?' + urllib.parse.urlencode(p_c2), headers={'User-Agent': 'Mozilla/5.0'})
            raw_c2 = urllib.request.urlopen(req_c2, timeout=25).read()
            arr_c2 = cv2.imdecode(np.frombuffer(raw_c2, np.uint8), cv2.IMREAD_COLOR)

            if arr_cor2 is None or arr_c2 is None:
                continue

            gray_cor2 = cv2.cvtColor(arr_cor2, cv2.COLOR_BGR2GRAY)
            gray_c2 = cv2.cvtColor(arr_c2, cv2.COLOR_BGR2GRAY)
            comp = np.hstack([gray_cor2, gray_c2])
            comp_bgr = cv2.cvtColor(comp, cv2.COLOR_GRAY2BGR)

            dt = datetime.strptime(date_cor2, '%Y-%m-%d %H:%M:%S')
            time_str = dt.strftime('%Y%m%d_%H%M%S')
            filename = f'combined_{time_str}_stereo-COR2A_lasco-C2.jpg'
            target_path = os.path.join(output_dir, filename)

            if not os.path.exists(target_path):
                cv2.imwrite(target_path, comp_bgr)
                print(f"   -> [INGESTED] {filename}")
                saved_paths.append(target_path)
        except Exception as e:
            print(f"   -> [INGESTION NOTICE] Skipped interval step {step}: {e}")

    print(f"[INGESTION COMPLETE] Successfully acquired {len(saved_paths)} new observation composites.")
    return saved_paths


# ---------------------------------------------------------------------------
# 2. CME Event Detection & High-Confidence Pseudo-Label Generation
# ---------------------------------------------------------------------------
def generate_pseudo_labels_for_daily_images(image_paths, archive_dir=DAILY_DATASET_DIR):
    os.makedirs(archive_dir, exist_ok=True)
    pipeline = CMEAutomationPipeline(enable_gcs=False)
    new_pairs = []

    print(f"[PSEUDO-LABELING] Evaluating {len(image_paths)} incoming images for active CME signatures...")

    for img_p in image_paths:
        try:
            filename = os.path.basename(img_p)
            base_name, _ = os.path.splitext(filename)
            target_img = os.path.join(archive_dir, filename)
            target_mask = os.path.join(archive_dir, f"{base_name}_mask.png")

            # Predict initial mask and retain calibrated confidence. Area alone
            # is not sufficient evidence for a pseudo-label because a bloated
            # streamer mask can be larger than a real CME.
            _, pred_mask, prob_cme = pipeline.predict_mask(img_p, return_probs=True)
            cme_pixels = np.sum(np.isin(pred_mask, [1, 2]))
            height, width = pred_mask.shape
            mid_x = width // 2
            stereo_pixels = int(np.isin(pred_mask[:, :mid_x], [1, 2]).sum())
            lasco_pixels = int(np.isin(pred_mask[:, mid_x:], [1, 2]).sum())
            predicted = np.isin(pred_mask, [1, 2])
            mean_confidence = float(prob_cme[predicted].mean()) if predicted.any() else 0.0
            max_allowed_pixels = int(0.40 * height * width)

            # Require confident, bounded, dual-view support. Pairs that fail
            # remain available for human review but cannot train the model.
            accepted = (
                1200 < cme_pixels <= max_allowed_pixels
                and stereo_pixels >= 150
                and lasco_pixels >= 150
                and mean_confidence >= 0.65
            )
            if accepted:
                img_cv = cv2.imread(img_p)
                cv2.imwrite(target_img, img_cv)
                cv2.imwrite(target_mask, pred_mask)
                new_pairs.append((target_img, target_mask))
                print(
                    f"   -> [CME CANDIDATE] {filename} (Area: {cme_pixels} px, "
                    f"Stereo: {stereo_pixels}, LASCO: {lasco_pixels}, "
                    f"Mean P: {mean_confidence:.3f}) -> Saved to replay staging."
                )
            else:
                print(
                    f"   -> [REJECTED PSEUDO-LABEL] {filename} (Area: {cme_pixels}, "
                    f"Stereo: {stereo_pixels}, LASCO: {lasco_pixels}, "
                    f"Mean P: {mean_confidence:.3f}) -> Skipped."
                )
        except Exception as e:
            print(f"   -> [ERROR] Failed to process {img_p}: {e}")

    print(f"[PSEUDO-LABELING COMPLETE] Staged {len(new_pairs)} high-confidence daily training pairs.")
    return new_pairs


# ---------------------------------------------------------------------------
# 3. Experience Replay Dataset (Strict 80/20 Rule)
# ---------------------------------------------------------------------------
class ExperienceReplayDataset(Dataset):
    def __init__(self, golden_train_dir=GOLDEN_TRAIN_DIR, halo_dir=HALO_BENCHMARK_DIR, daily_dir=DAILY_DATASET_DIR, img_size=(1024, 512), total_epoch_samples=200):
        self.img_size = img_size
        self.total_epoch_samples = total_epoch_samples

        # 1. Collect Golden Benchmark pairs
        self.golden_pairs = []
        if os.path.exists(golden_train_dir):
            masks = sorted([f for f in os.listdir(golden_train_dir) if f.endswith('_mask.png')])
            for m in masks:
                base = m[:-9]
                for ext in ['.jpg', '.png']:
                    ip = os.path.join(golden_train_dir, base + ext)
                    if os.path.exists(ip):
                        self.golden_pairs.append((ip, os.path.join(golden_train_dir, m)))
                        break

        if os.path.exists(halo_dir):
            h_masks = sorted([f for f in os.listdir(halo_dir) if f.endswith('_mask.png')])
            for m in h_masks:
                base = m[:-9]
                for ext in ['.jpg', '.png']:
                    ip = os.path.join(halo_dir, base + ext)
                    if os.path.exists(ip):
                        self.golden_pairs.append((ip, os.path.join(halo_dir, m)))
                        break

        # 2. Collect Daily New pairs
        self.daily_pairs = []
        if os.path.exists(daily_dir):
            d_masks = sorted([f for f in os.listdir(daily_dir) if f.endswith('_mask.png')])
            for m in d_masks:
                base = m[:-9]
                for ext in ['.jpg', '.png']:
                    ip = os.path.join(daily_dir, base + ext)
                    if os.path.exists(ip):
                        self.daily_pairs.append((ip, os.path.join(daily_dir, m)))
                        break

        print(f"[REPLAY BUFFER] Loaded {len(self.golden_pairs)} Golden Benchmark pairs and {len(self.daily_pairs)} Daily pairs.")
        if len(self.golden_pairs) == 0:
            raise RuntimeError(f"Golden Benchmark dataset not found at {golden_train_dir}!")

    def __len__(self):
        return self.total_epoch_samples

    def __getitem__(self, idx):
        # 80/20 Experience Replay Rule: 80% chance of golden sample, 20% chance of daily sample (if available)
        use_daily = (len(self.daily_pairs) > 0) and (random.random() < 0.20)
        
        if use_daily:
            img_path, mask_path = random.choice(self.daily_pairs)
        else:
            img_path, mask_path = random.choice(self.golden_pairs)

        img = Image.open(img_path).convert('RGB').resize(self.img_size, Image.BILINEAR)
        mask = Image.open(mask_path).resize(self.img_size, Image.NEAREST)

        # Raw normalization without CLAHE noise amplification (Rule 6)
        img_np = np.array(img, dtype=np.float32) / 255.0
        mask_np = np.array(mask, dtype=np.int64)

        # To PyTorch tensors
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask_np).long()

        return img_tensor, mask_tensor


# ---------------------------------------------------------------------------
# 4. Retraining Execution & Quality Gate
# ---------------------------------------------------------------------------
def run_daily_retrain_cycle(
    base_model_path=DEFAULT_MODEL_PATH,
    epochs=3,
    lr=1e-5,
    min_val_dice=0.8000,
    dry_run=False,
    device=None,
    total_samples=200
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 75)
    print("CONTINUOUS DAILY RETRAINING CYCLE (EXPERIENCE REPLAY + QUALITY GATE)")
    target_str = f"Dice >= {min_val_dice:.4f}" if min_val_dice is not None else "Dynamic (>= 95% of Live Baseline)"
    print(f"Device: {device} | Base Model: {base_model_path} | Target Quality Gate: {target_str}")

    # Guard: the replay pool, daily pairs and validation gate below are single-frame images. Running
    # them against a temporal_v1 (running-difference) production model would silently corrupt it,
    # so refuse until this retrainer is ported to temporal_input composites.
    if os.path.exists(base_model_path):
        from cme.cme_pipeline import checkpoint_input_format
        _ck = torch.load(base_model_path, map_location='cpu', weights_only=False)
        if checkpoint_input_format(_ck, base_model_path) == 'temporal_v1':
            msg = ("[RETRAIN SKIPPED] Production model expects temporal_v1 inputs; daily retraining is not "
                   "yet ported to running-difference composites. Production checkpoints left untouched.")
            print(msg)
            history = []
            if os.path.exists(AUDIT_LOG_PATH):
                try:
                    history = json.load(open(AUDIT_LOG_PATH, 'r', encoding='utf-8'))
                except Exception:
                    history = []
            history.append({'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S'), 'base_model': base_model_path,
                            'status': 'SKIPPED_TEMPORAL_NOT_PORTED'})
            json.dump(history, open(AUDIT_LOG_PATH, 'w', encoding='utf-8'), indent=2)
            return 0.0, False

    # 1. Prepare Replay Buffer
    dataset = ExperienceReplayDataset(total_epoch_samples=total_samples)
    train_loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)

    # 2. Prepare an event-disjoint Golden Validation Loader. Reusing the
    # Roboflow folder split leaks frames from the same CME event across sets.
    _, val_loader, _ = get_dataloaders(
        data_dir=os.path.join(ROOT, "data"),
        batch_size=2,
        augment_train=False,
        event_grouped=True,
        split_seed=42,
    )

    # 3. Instantiate and load model
    model = UNetCMESegmenter(num_classes=3).to(device)
    if os.path.exists(base_model_path):
        try:
            ckpt = torch.load(base_model_path, map_location=device, weights_only=True)
        except Exception:
            ckpt = torch.load(base_model_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        baseline_dice = ckpt.get('best_cme_dice', float('nan'))
        print(f"[BASE MODEL] Successfully loaded baseline checkpoint. Baseline Dice: {baseline_dice:.4f}")
    else:
        baseline_dice = 0.8000
        print(f"[BASE MODEL WARNING] {base_model_path} not found! Initializing fresh weights.")

    # Measure live baseline Dice on validation set before retraining
    model.eval()
    initial_val_scores = []
    with torch.no_grad():
        for batch in val_loader:
            imgs, masks = batch[0].to(device), batch[1].to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            for p, t in zip(preds, masks):
                initial_val_scores.append(calculate_cme_dice(p, t))
    live_baseline_dice = float(np.mean(initial_val_scores)) if initial_val_scores else 0.4500
    print(f"[LIVE BASELINE] Evaluated current model on event-disjoint Golden Validation masks: Dice = {live_baseline_dice:.4f}")

    # Effective quality gate: must retain at least 95% of live baseline performance (or user-specified min_val_dice)
    # The event-grouped valid events were seen by the production model during its
    # original frame-level training, so an absolute 0.80 bar passes almost trivially
    # (~0.95 live). Also require non-regression against the live baseline, which still
    # detects catastrophic forgetting on these masks.
    if min_val_dice is not None:
        required_dice = round(max(min_val_dice, live_baseline_dice - NON_REGRESSION_TOLERANCE), 4)
    else:
        required_dice = round(live_baseline_dice * 0.95, 4)
    print(f"[QUALITY GATE THRESHOLD] Candidate model must achieve Val CME Dice >= {required_dice:.4f}")

    # Freeze encoder layers to prevent catastrophic forgetting (Rule 5 & Rule 13)
    for name, param in model.named_parameters():
        if any(enc in name for enc in ['enc1', 'enc2', 'enc3', 'enc4']):
            param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[FROZEN ENCODER] Trainable parameters in decoder/head: {trainable_params:,}")

    class_weights = torch.tensor([1.0, 5.0, 2.0], device=device)
    criterion = CombinedLoss(num_classes=3, weights=class_weights)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)

    # 4. Fine-tuning Loop
    model.train()
    for ep in range(1, epochs + 1):
        running_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / max(1, len(train_loader))
        print(f"   -> Epoch {ep}/{epochs} - Train Loss: {avg_loss:.4f}")

    # 5. Strict Validation Quality Gate
    model.eval()
    val_dice_scores = []
    print("\n[QUALITY GATE] Evaluating candidate model against event-disjoint Golden Validation masks...")

    with torch.no_grad():
        for batch in val_loader:
            imgs, masks = batch[0].to(device), batch[1].to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            for p, t in zip(preds, masks):
                val_dice_scores.append(calculate_cme_dice(p, t))

    candidate_dice = float(np.mean(val_dice_scores))
    print(f"[QUALITY GATE RESULT] Candidate Model Val CME Dice: {candidate_dice:.4f} (Required: >= {required_dice:.4f})")

    # 6. Promotion or Rollback Decision
    os.makedirs(CHECKPOINT_ARCHIVE_DIR, exist_ok=True)
    timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    audit_record = {
        'timestamp': timestamp_str,
        'base_model': base_model_path,
        'baseline_dice': baseline_dice,
        'live_baseline_dice': live_baseline_dice,
        'candidate_dice': candidate_dice,
        'min_val_dice_threshold': required_dice,
        'epochs': epochs,
        'num_daily_pairs': len(dataset.daily_pairs),
        'num_golden_pairs': len(dataset.golden_pairs),
    }

    if dry_run:
        print("[DRY-RUN] Retraining simulation complete. No files written.")
        audit_record['status'] = 'DRY_RUN_PASSED' if candidate_dice >= required_dice else 'DRY_RUN_FAILED'
        return candidate_dice, False

    if candidate_dice >= required_dice:
        # Pass: Archive previous production checkpoint
        backup_path = os.path.join(CHECKPOINT_ARCHIVE_DIR, f"cme_unet_backup_{timestamp_str}.pth")
        if os.path.exists(base_model_path):
            import shutil
            shutil.copy2(base_model_path, backup_path)
            print(f"[ARCHIVE] Saved previous production checkpoint to: {backup_path}")

        # Save new production model
        torch.save({
            'model_state_dict': model.state_dict(),
            'best_cme_dice': candidate_dice,
            'updated_at': timestamp_str,
            'status': 'production_promoted'
        }, base_model_path)
        print(f"[PROMOTION SUCCESS] Candidate model promoted to {base_model_path}!")
        audit_record['status'] = 'PROMOTED'
        audit_record['backup_path'] = backup_path
        promoted = True
    else:
        print(f"[QUALITY GATE REJECTED] Candidate Dice ({candidate_dice:.4f}) < {required_dice:.4f}. Preserving production model.")
        audit_record['status'] = 'REJECTED_QUALITY_GATE_FAILED'
        promoted = False

    # Append to Audit Log
    history = []
    if os.path.exists(AUDIT_LOG_PATH):
        try:
            with open(AUDIT_LOG_PATH, 'r', encoding='utf-8') as f:
                history = json.load(f)
        except Exception:
            history = []
    history.append(audit_record)
    with open(AUDIT_LOG_PATH, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)

    return candidate_dice, promoted


# ---------------------------------------------------------------------------
# 5. Full Daily Execution Workflow & Daemon
# ---------------------------------------------------------------------------
def run_full_daily_workflow(hours_back=24, min_val_dice=0.8000, dry_run=False):
    print("=" * 75)
    print("STARTING FULL AUTOMATED DAILY CME INGESTION & RETRAINING WORKFLOW")
    print("=" * 75)

    # 1. Helioviewer ingestion
    new_images = fetch_daily_helioviewer_observations(hours_back=hours_back)

    # 2. Pseudo-labeling
    if new_images:
        generate_pseudo_labels_for_daily_images(new_images)

    # 3. Retraining cycle
    val_dice, promoted = run_daily_retrain_cycle(min_val_dice=min_val_dice, dry_run=dry_run)
    print("=" * 75)
    print(f"WORKFLOW COMPLETED: Val Dice={val_dice:.4f} | Checkpoint Promoted={promoted}")
    print("=" * 75)
    return val_dice, promoted


def run_daemon(interval_hours=24, min_val_dice=0.8000):
    print(f"[DAEMON STARTED] Running Continuous Daily CME Retrainer every {interval_hours} hours...")
    while True:
        try:
            run_full_daily_workflow(hours_back=interval_hours, min_val_dice=min_val_dice)
        except Exception as e:
            print(f"[DAEMON ERROR] Retraining cycle encountered error: {e}")
        
        sleep_sec = interval_hours * 3600
        print(f"[DAEMON] Next cycle scheduled in {interval_hours} hours ({sleep_sec}s). Sleeping...")
        time.sleep(sleep_sec)


# ---------------------------------------------------------------------------
# 6. CLI Entry Point
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Continuous Daily CME Retrainer")
    parser.add_argument('--once', action='store_true', help="Run single daily ingestion & retrain cycle immediately")
    parser.add_argument('--daemon', action='store_true', help="Run in continuous background daemon mode")
    parser.add_argument('--retrain-only', action='store_true', help="Run retraining on existing dataset without fetching")
    parser.add_argument('--hours', type=int, default=24, help="Hours of observations to fetch (default: 24)")
    parser.add_argument('--interval-hours', type=int, default=24, help="Daemon cycle interval in hours (default: 24)")
    parser.add_argument('--min-dice', type=float, default=0.8000, help="Minimum validation Dice for Quality Gate")
    parser.add_argument('--dry-run', action='store_true', help="Simulate retraining without overwriting checkpoints")

    args = parser.parse_args()

    if args.daemon:
        run_daemon(interval_hours=args.interval_hours, min_val_dice=args.min_dice)
    elif args.retrain_only:
        run_daily_retrain_cycle(min_val_dice=args.min_dice, dry_run=args.dry_run)
    else:
        run_full_daily_workflow(hours_back=args.hours, min_val_dice=args.min_dice, dry_run=args.dry_run)
