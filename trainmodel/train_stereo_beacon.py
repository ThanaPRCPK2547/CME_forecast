"""Dedicated trainer: STEREO beacon.
Contains its own model, losses and training loop; does not call another trainer.
Shared dataset and metric utilities keep preprocessing and scoring compatible.
Defaults are a new fine-tuning recipe, not a claim of exact historical reproduction.
"""
import json
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, ROOT)
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from trainmodel.dataset_prep import get_dataloaders, get_halo_valid_loader
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'training'))
from seg_metrics import SegMetrics

# ==========================================
# 1. PyTorch U-Net Model Definition
# ==========================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class UNetCMESegmenter(nn.Module):
    def __init__(self, in_channels=3, num_classes=3):
        super(UNetCMESegmenter, self).__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        
        self.bottleneck = DoubleConv(512, 1024)
        
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        
        self.out_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        
        b = self.bottleneck(self.pool4(e4))
        
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        return self.out_conv(d1)

# ==========================================
# 2. Focal Loss + Dice Loss (Combined)
# ==========================================
# Mask value for pixels without a label. data/temporal_v1/limb_stereo_aug adds Halo-training
# frames to the Limb set with their LASCO half set to this value, so the Limb Expert learns
# STEREO views from 2010-2013 without learning the Halo regime in LASCO (Rule 12).
IGNORE_INDEX = 255

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, num_classes=3):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha  # class weights tensor

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none',
                                  ignore_index=IGNORE_INDEX)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        valid = (targets != IGNORE_INDEX).float()
        return (focal_loss * valid).sum() / valid.sum().clamp(min=1.0)

class FocalTverskyLoss(nn.Module):
    def __init__(self, num_classes=3, gamma=2.0, weights=None, alpha=0.7, beta=0.3):
        super(FocalTverskyLoss, self).__init__()
        self.num_classes = num_classes
        self.focal = FocalLoss(gamma=gamma, alpha=weights, num_classes=num_classes)
        self.alpha = alpha  # Weight for False Positives (penalize hallucinations)
        self.beta = beta    # Weight for False Negatives

    def forward(self, inputs, targets):
        focal_loss = self.focal(inputs, targets)
        
        # Tversky Loss component (pixels labelled IGNORE_INDEX contribute nothing)
        valid = (targets != IGNORE_INDEX).unsqueeze(1).float()
        probs = F.softmax(inputs, dim=1) * valid
        targets_one_hot = F.one_hot(targets.masked_fill(targets == IGNORE_INDEX, 0),
                                    num_classes=self.num_classes).permute(0, 3, 1, 2).float() * valid
        
        dims = (0, 2, 3)
        # True Positives
        tp = torch.sum(probs * targets_one_hot, dim=dims)
        # False Positives (predicted but not in target)
        fp = torch.sum(probs * (1. - targets_one_hot), dim=dims)
        # False Negatives (in target but not predicted)
        fn = torch.sum((1. - probs) * targets_one_hot, dim=dims)
        
        # Compute Tversky score strictly on foreground CME classes (Class 1: LASCO, Class 2: STEREO)
        # Background (Class 0) has ~90% of pixels and will overpower/invert the CME penalty weights
        tp_cme = tp[1:]
        fp_cme = fp[1:]
        fn_cme = fn[1:]
        tversky_score = (tp_cme + 1e-6) / (tp_cme + self.alpha * fp_cme + self.beta * fn_cme + 1e-6)
        tversky_loss = 1. - torch.mean(tversky_score)
        
        return focal_loss + tversky_loss




def calculate_cme_dice(preds, targets):
    cme_pred = ((preds == 1) | (preds == 2)).float()
    cme_target = ((targets == 1) | (targets == 2)).float()
    
    intersection = torch.sum(cme_pred * cme_target)
    cardinality = torch.sum(cme_pred + cme_target)
    
    if cardinality == 0:
        return 1.0
    return (2. * intersection / (cardinality + 1e-6)).item()

# ==========================================
# 3. Training Loop Function (Optimized)
# ==========================================
PRODUCTION_CHECKPOINTS = {
    "cme_unet_best.pth", "cme_unet_latest.pth",
    "cme_unet_halo_v2.pth", "cme_unet_halo_v2_latest.pth",
}
# "full": encoder + bottleneck frozen (stable default for tiny Halo cohorts).
# "early": only enc1/enc2 frozen, as specified by Rule 5.
HALO_FREEZE_LAYERS = {
    "full": ('enc1', 'enc2', 'enc3', 'enc4', 'bottleneck'),
    "early": ('enc1', 'enc2'),
}

def train_model(epochs=100, batch_size=4, lr=None, lr_min=1e-06, save_path=None, base_checkpoint=None, early_stopping_patience=None, reset_lr=False, use_amp=True):
    halo_mode = HALO_MODE
    (temporal, current_only) = (True, False)
    data_dir = TRAIN_DATA_DIR
    min_mean_brightness, filter_empty_cme = 10.0, True
    (split_seed, halo_source, halo_max_cme_fraction) = (42, 'temporal_v1', 1.0)
    finetune_from_limb = base_checkpoint is not None
    halo_freeze = 'full'
    allow_production_overwrite = False
    (extra_train_dir, extra_fraction, select_extra_dir) = (None, 0.3, None)
    (swa_from, freeze_early_encoder) = (None, False)
    freeze_bn = MODEL_KEY == 'limb'
    select_metric = SELECT_METRIC
    if save_path is None:
        save_path = default_output()
    check_output(save_path)
    if base_checkpoint and (not os.path.isfile(base_checkpoint)):
        raise FileNotFoundError(base_checkpoint)
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    save_name = os.path.basename(save_path)
    if save_name in PRODUCTION_CHECKPOINTS and (not allow_production_overwrite):
        raise RuntimeError(f'Refusing to write production checkpoint {save_name}. Save to a *_candidate.pth path, or pass --allow-production-overwrite explicitly.')
    if halo_freeze not in HALO_FREEZE_LAYERS:
        raise ValueError(f'halo_freeze must be one of {sorted(HALO_FREEZE_LAYERS)}')
    frozen_layers = HALO_FREEZE_LAYERS[halo_freeze]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if lr is None:
        lr = 0.0001
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    print(f'Using device for training: {device}')
    model_name = 'UNet (Standard)'
    patience_str = f'{early_stopping_patience} epochs' if early_stopping_patience and early_stopping_patience > 0 else 'Disabled'
    print(f'Training Configuration:')
    print(f'  Model: {model_name}')
    print(f'  Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr} -> {lr_min}')
    loss_name = 'FocalTversky (alpha=0.7, beta=0.3)'
    scheduler_name = 'CosineAnnealing'
    print(f'  Loss: {loss_name} | Scheduler: {scheduler_name}')
    print(f'  Mixed Precision (AMP): {use_amp} | Early Stopping: {patience_str}')
    print(f'  Data Augmentation: Geometry-preserving brightness/contrast jitter')
    from trainmodel import dataset_prep
    dataset_prep.set_temporal_input(True)
    input_format = 'temporal_v1'
    from torch.utils.data import DataLoader, ConcatDataset, Subset
    from trainmodel.dataset_prep import CMESegmentationDataset, _halo_split_dataset
    import numpy as np
    train_ds = CMESegmentationDataset(data_dir, split='train', min_mean_brightness=min_mean_brightness, filter_empty_cme=filter_empty_cme, augment=True)
    valid_ds = CMESegmentationDataset(VALID_DATA_DIR, split='valid', min_mean_brightness=min_mean_brightness, filter_empty_cme=False, augment=False)
    if not len(train_ds) or not len(valid_ds):
        raise ValueError('Training and validation datasets must be non-empty after filtering')
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    if extra_train_dir:
        from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
        from trainmodel.dataset_prep import CMESegmentationDataset
        gt_ds = train_loader.dataset
        extra_ds = CMESegmentationDataset(extra_train_dir, split='train', min_mean_brightness=min_mean_brightness, filter_empty_cme=True, augment=True)
        (n_gt, n_ex) = (len(gt_ds), len(extra_ds))
        if not n_ex:
            raise ValueError('Extra training dataset is empty after filtering')
        weights = [(1.0 - extra_fraction) / n_gt] * n_gt + [extra_fraction / n_ex] * n_ex
        n_draw = int(round(n_gt / (1.0 - extra_fraction)))
        train_loader = DataLoader(ConcatDataset([gt_ds, extra_ds]), batch_size=batch_size, sampler=WeightedRandomSampler(weights, n_draw, replacement=True), num_workers=0, pin_memory=False)
        print(f'[EXTRA] {n_ex} frames from {extra_train_dir} mixed at {extra_fraction:.0%} of {n_draw} draws/epoch ({n_gt} human-labelled frames)')
    select_loader = None
    if select_extra_dir:
        from trainmodel.dataset_prep import CMESegmentationDataset
        from torch.utils.data import DataLoader
        select_loader = DataLoader(CMESegmentationDataset(select_extra_dir, split='valid', min_mean_brightness=min_mean_brightness, filter_empty_cme=False, augment=False), batch_size=batch_size, shuffle=False, num_workers=0)
        print(f'[SELECT] best epoch chosen on gate valid + {len(select_loader.dataset)} frames of {select_extra_dir}/valid')
    halo_valid_loader = None
    model = UNetCMESegmenter(num_classes=3).to(device)
    class_weights = torch.tensor([1.0, 5.0, 2.0], device=device)
    (tversky_alpha, tversky_beta) = (0.7, 0.3)
    criterion = FocalTverskyLoss(num_classes=3, gamma=2.0, weights=class_weights, alpha=tversky_alpha, beta=tversky_beta)
    scaler = GradScaler(enabled=use_amp)
    best_cme_dice = -1.0
    start_epoch = 1
    patience_counter = 0
    if '_best.pth' in save_path:
        latest_path = save_path.replace('_best.pth', '_latest.pth')
    else:
        latest_path = save_path.replace('.pth', '_latest.pth')
    limb_model_path = base_checkpoint or os.path.join(ROOT, 'model', 'cme_unet_best.pth')
    resume_from_latest = False
    checkpoint = None
    if finetune_from_limb and os.path.exists(limb_model_path):
        checkpoint = torch.load(limb_model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"[FINETUNE] Loaded base weights from {limb_model_path} (stored Dice: {checkpoint.get('best_cme_dice', float('nan')):.4f}) as base.")
    elif os.path.exists(latest_path) and (not reset_lr):
        checkpoint = torch.load(latest_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        patience_counter = checkpoint.get('patience_counter', 0)
        best_cme_dice = checkpoint.get('best_cme_dice', 0.0)
        resume_from_latest = True
        print(f'=> Resuming from checkpoint: Epoch {start_epoch - 1} (Best CME Dice: {best_cme_dice:.4f})')
        print(f'=> Continuing training from Epoch {start_epoch} to {epochs}...')
    elif os.path.exists(latest_path) and reset_lr:
        checkpoint = torch.load(latest_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        best_cme_dice = checkpoint.get('best_cme_dice', 0.0)
        print(f'[RESET-LR] Loaded model weights but RESET LR scheduler to {lr} (fresh start).')
    if freeze_early_encoder:
        for name in ('enc1', 'enc2'):
            for parameter in getattr(model, name).parameters():
                parameter.requires_grad = False
        print('[STABILITY] Frozen enc1/enc2 including BatchNorm statistics')
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    wd = 0.001 if False or freeze_early_encoder else 0.0001
    optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=wd)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr_min)
    if resume_from_latest and checkpoint and ('optimizer_state_dict' in checkpoint):
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                if False and getattr(scheduler, 'mode', 'max') != 'max':
                    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, threshold=0.001, min_lr=lr_min)
                    print("[WARN] Discarded stale mode='min' scheduler state; using Halo-Dice plateau scheduler.")
        except Exception as e:
            print(f'[WARN] Could not resume optimizer state: {e}. Starting optimizer fresh.')
    print(f"\n{'=' * 70}")
    print(f'STARTING OPTIMIZED TRAINING: {epochs} EPOCHS')
    print(f"{'=' * 70}\n")
    history_path = save_path.replace('.pth', '_history.json')
    curves_path = save_path.replace('.pth', '_training_curves.png')
    history = []
    if os.path.exists(history_path) and start_epoch > 1:
        try:
            history = [r for r in json.load(open(history_path))['epochs'] if r['epoch'] < start_epoch]
        except Exception:
            history = []
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        if freeze_bn:
            for mod in model.modules():
                if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                    mod.eval()
        if freeze_early_encoder:
            model.enc1.eval()
            model.enc2.eval()
        train_loss = 0.0
        start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        train_metrics = SegMetrics(full=False)
        grad_norms = []
        current_lr = optimizer.param_groups[0]['lr']
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch:03d}/{epochs:03d} [Train] LR={current_lr:.2e}', leave=False)
        for (imgs, masks, _) in train_pbar:
            (imgs, masks) = (imgs.to(device), masks.to(device))
            optimizer.zero_grad()
            with autocast(enabled=use_amp):
                outputs = model(imgs)
                loss = criterion(outputs, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gn = torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.grad is not None], float('inf'))
            if torch.isfinite(gn):
                grad_norms.append(float(gn))
            scaler.step(optimizer)
            scaler.update()
            loss_val = loss.item()
            train_loss += loss_val * imgs.size(0)
            train_metrics.update(outputs.detach(), masks)
            train_pbar.set_postfix({'loss': f'{loss_val:.4f}'})
        train_loss = train_loss / len(train_loader.dataset)
        model.eval()
        val_loss = 0.0
        val_cme_dices = []
        val_metrics = SegMetrics(full=True)
        val_pbar = tqdm(valid_loader, desc=f'Epoch {epoch:03d}/{epochs:03d} [Valid]', leave=False)
        with torch.no_grad():
            for (imgs, masks, _) in val_pbar:
                (imgs, masks) = (imgs.to(device), masks.to(device))
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                val_loss += loss.item() * imgs.size(0)
                preds = torch.argmax(outputs, dim=1)
                for (p, t) in zip(preds, masks):
                    val_cme_dices.append(calculate_cme_dice(p, t))
                val_metrics.update(outputs, masks)
                val_pbar.set_postfix({'val_loss': f'{loss.item():.4f}'})
        val_loss = val_loss / len(valid_loader.dataset)
        avg_cme_dice = sum(val_cme_dices) / len(val_cme_dices) if val_cme_dices else 0.0
        halo_cme_dice = None
        if halo_valid_loader is not None:
            halo_dices = []
            with torch.no_grad():
                for (imgs, masks, _) in halo_valid_loader:
                    (imgs, masks) = (imgs.to(device), masks.to(device))
                    outputs = model(imgs)
                    preds = torch.argmax(outputs, dim=1)
                    for (p, t) in zip(preds, masks):
                        halo_dices.append(calculate_cme_dice(p, t))
            halo_cme_dice = sum(halo_dices) / len(halo_dices) if halo_dices else 0.0
        promotion_dice = avg_cme_dice
        promotion_dice = sum(val_metrics.img['stereo_dice']) / max(len(val_metrics.img['stereo_dice']), 1)
        extra_cme_dice = None
        if select_loader is not None:
            extra_dices = []
            with torch.no_grad():
                for (imgs, masks, _) in select_loader:
                    (imgs, masks) = (imgs.to(device), masks.to(device))
                    for (p, t) in zip(torch.argmax(model(imgs), dim=1), masks):
                        extra_dices.append(calculate_cme_dice(p, t))
            extra_cme_dice = sum(extra_dices) / len(extra_dices)
        elapsed = time.time() - start_time
        scheduler.step()
        improved = ''
        if promotion_dice > best_cme_dice:
            improved = ' ** NEW BEST **'
        halo_str = f' | Halo Dice (held-out): {halo_cme_dice:.4f}' if halo_cme_dice is not None else ''
        print(f'Epoch {epoch:03d}/{epochs:03d} [{elapsed:.1f}s] LR={current_lr:.2e} - Train: {train_loss:.4f} | Val: {val_loss:.4f} | CME Dice (Limb): {avg_cme_dice:.4f}{halo_str}' + (f' | Heldout: {extra_cme_dice:.4f} | Select: {promotion_dice:.4f}' if extra_cme_dice is not None else '') + improved)
        rec = {'epoch': epoch, 'lr': current_lr, 'train_loss': round(train_loss, 6), 'val_loss': round(val_loss, 6)}
        tm = train_metrics.result('train_')
        rec.update({k: tm[k] for k in ('train_cme_dice', 'train_iou', 'train_lasco_dice', 'train_stereo_dice', 'train_precision', 'train_recall')})
        rec.update({k: v for (k, v) in val_metrics.result('val_').items() if k != 'val_cme_dice'})
        rec['val_cme_dice'] = round(avg_cme_dice, 6)
        if extra_cme_dice is not None:
            rec['heldout_cme_dice'] = round(extra_cme_dice, 6)
            rec['select_cme_dice'] = round(promotion_dice, 6)
        rec['generalization_gap_dice'] = round(rec['train_cme_dice'] - avg_cme_dice, 6) if rec['train_cme_dice'] is not None else None
        rec['grad_norm_mean'] = round(sum(grad_norms) / len(grad_norms), 4) if grad_norms else None
        rec['grad_norm_max'] = round(max(grad_norms), 4) if grad_norms else None
        rec['gpu_peak_mb'] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else None
        rec['halo_cme_dice'] = round(halo_cme_dice, 6) if halo_cme_dice is not None else None
        rec['seconds'] = round(elapsed, 1)
        history.append(rec)
        try:
            json.dump({'save_path': save_path, 'epochs': history}, open(history_path + '.tmp', 'w'), indent=1)
            os.replace(history_path + '.tmp', history_path)
            sys.path.insert(0, os.path.join(ROOT, 'scripts', 'training'))
            from plot_training_history import plot_history
            plot_history(history, curves_path, title=f'Training history - {os.path.basename(save_path)}')
        except Exception as exc:
            print(f'  [warn] training curves not written: {exc}')
        if promotion_dice > best_cme_dice:
            best_cme_dice = promotion_dice
            patience_counter = 0
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'best_cme_dice': best_cme_dice, 'limb_cme_dice': avg_cme_dice, 'halo_cme_dice': halo_cme_dice, 'input_format': input_format, 'training_model': MODEL_KEY, **CHECKPOINT_METADATA}, save_path)
            print(f"  -> Model saved with Best {'Limb'} CME Dice: {best_cme_dice:.4f}")
        else:
            patience_counter += 1
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'best_cme_dice': best_cme_dice, 'limb_cme_dice': avg_cme_dice, 'halo_cme_dice': halo_cme_dice, 'input_format': input_format, 'training_model': MODEL_KEY, **CHECKPOINT_METADATA, 'patience_counter': patience_counter}, latest_path + '.tmp')
        os.replace(latest_path + '.tmp', latest_path)
        if swa_from and epoch >= swa_from:
            swa_path = save_path.replace('.pth', '_swa.pth')
            cur = {k: v.detach().float().cpu() for (k, v) in model.state_dict().items()}
            prev = torch.load(swa_path, map_location='cpu', weights_only=False) if os.path.exists(swa_path) else None
            if prev is None or epoch not in prev['epochs']:
                n = len(prev['epochs']) if prev else 0
                avg = cur if prev is None else {k: (prev['model_state_dict'][k].float() * n + cur[k]) / (n + 1) if cur[k].is_floating_point() else cur[k] for k in cur}
                torch.save({'model_state_dict': avg, 'epochs': (prev['epochs'] if prev else []) + [epoch], 'input_format': input_format, 'training_model': MODEL_KEY, **CHECKPOINT_METADATA, 'best_cme_dice': None}, swa_path + '.tmp')
                os.replace(swa_path + '.tmp', swa_path)
        if early_stopping_patience and early_stopping_patience > 0 and (patience_counter >= early_stopping_patience):
            print(f'Early stopping after {early_stopping_patience} epochs without improvement.')
            break
    print(f"\n{'=' * 70}")
    print(f'Training Complete. Best Model: {save_path} (Val CME Dice: {best_cme_dice:.4f})')
    print(f"{'=' * 70}")
    if data_dir is not None and os.path.exists(save_path):
        try:
            from evaluate_segmentation import run as final_eval
            (_, prefix) = final_eval(save_path, VALID_DATA_DIR, 'valid', batch_size=batch_size)
            print(f'Final evaluation (valid) -> {prefix}.png / .json')
        except Exception as exc:
            print(f'  [warn] final evaluation not written: {exc}')
    return model



# Dedicated training configuration for STEREO beacon.
MODEL_KEY = 'stereo_beacon'
HALO_MODE = False
SELECT_METRIC = 'stereo'
TRAIN_DATA_DIR = os.path.join(ROOT, 'data', 'temporal_v1', 'limb_stereo_beacon')
VALID_DATA_DIR = os.path.join(ROOT, 'data', 'temporal_v1', 'limb_stereo_beacon')
DEFAULT_BASE = os.path.join(ROOT, 'model', 'cme_unet_stereo_beacon.pth')
CHECKPOINT_METADATA = {}
PRODUCTION_NAMES = {'cme_unet_best.pth', 'cme_unet_halo_v2.pth',
    'cme_unet_stereo_panel.pth', 'cme_unet_limb_longgap.pth', 'cme_unet_stereo_beacon.pth'}


def default_output():
    from datetime import datetime
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    return os.path.join(ROOT, 'model', MODEL_KEY, stamp,
                        'cme_unet_' + MODEL_KEY + '_candidate.pth')


def check_output(path):
    resolved = os.path.realpath(path)
    if os.path.basename(resolved).lower() in PRODUCTION_NAMES:
        raise ValueError('Save to a candidate checkpoint, not a production model')
    if not str(path).endswith('.pth'):
        raise ValueError('Output must end with .pth')
    if os.path.exists(path):
        raise FileExistsError('Output already exists; choose a new run path: ' + str(path))


def validate_split(root, split):
    from pathlib import Path
    folder = Path(root) / split
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    masks = list(folder.glob('*_mask.png'))
    if not masks:
        raise ValueError('No labelled frames in ' + str(folder))
    for mask in masks:
        stem = mask.name[:-9]
        if not any((folder / (stem + ext)).is_file() for ext in ('.jpg', '.png')):
            raise FileNotFoundError('Missing image for ' + str(mask))
    return len(masks)


def main():
    import argparse
    import random
    import numpy as np
    parser = argparse.ArgumentParser(description='Train only STEREO beacon; independent training loop')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--patience', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-path', default=None)
    parser.add_argument('--base-checkpoint', default=DEFAULT_BASE)
    parser.add_argument('--from-scratch', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Check paths and pairs without training or writing weights')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.patience < 0:
        parser.error('epochs, batch-size and lr must be positive; patience must be non-negative')
    output = os.path.abspath(args.save_path or default_output())
    check_output(output)
    base = None if args.from_scratch else os.path.abspath(args.base_checkpoint)
    if base and not os.path.isfile(base):
        raise FileNotFoundError(base)
    counts = {'train': validate_split(TRAIN_DATA_DIR, 'train'),
              'valid': validate_split(VALID_DATA_DIR, 'valid')}
    if HALO_MODE:
        halo_root = os.path.join(ROOT, 'data', 'temporal_v1', 'halo')
        counts.update(halo_train=validate_split(halo_root, 'train'),
                      halo_valid=validate_split(halo_root, 'valid'))
    configure_metadata()
    config = {'model': MODEL_KEY, 'train_data': TRAIN_DATA_DIR, 'valid_data': VALID_DATA_DIR,
              'labelled_frames_before_filtering': counts, 'selection_metric': SELECT_METRIC,
              'base_checkpoint': base, 'output': output, 'seed': args.seed,
              'epochs': args.epochs, 'batch_size': args.batch_size, 'lr': args.lr,
              'checkpoint_metadata': CHECKPOINT_METADATA}
    print(json.dumps(config, indent=2))
    if args.dry_run:
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output.replace('.pth', '_config.json'), 'w', encoding='utf-8') as handle:
        json.dump(config, handle, indent=2)
    train_model(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                save_path=output, base_checkpoint=base,
                early_stopping_patience=args.patience or None,
                use_amp=torch.cuda.is_available())


def configure_metadata():
    import hashlib
    calibration = os.path.join(ROOT, 'data', 'stereo_beacon_fits', 'calibration.npz')
    with open(calibration, 'rb') as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    CHECKPOINT_METADATA['beacon_rendering'] = {
        'proc_version': 'bias-nsum-median-noise1e-3-bgevery3',
        'calibration_sha256': digest, 'lut': 'v1',
        'noise_max': 0.001, 'smooth': [1, 0.0], 'pairing': 'same-chain',
        'dataset': 'data/temporal_v1/limb_stereo_beacon'}

if __name__ == "__main__":
    main()
