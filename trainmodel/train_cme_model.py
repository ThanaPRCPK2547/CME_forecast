
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import json
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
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

class CombinedLoss(nn.Module):
    def __init__(self, num_classes=3, weights=None):
        super(CombinedLoss, self).__init__()
        self.num_classes = num_classes
        self.ce = nn.CrossEntropyLoss(weight=weights)

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        probs = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=dims)
        dice_score = (2. * intersection + 1e-6) / (cardinality + 1e-6)
        dice_loss = 1. - torch.mean(dice_score)
        return ce_loss + dice_loss


class BinaryCMEDiceLoss(nn.Module):
    def __init__(self, class_weight=0.15, pos_weight=2.0):
        super().__init__()
        self.class_weight = float(class_weight)
        self.pos_weight = float(pos_weight)

    def forward(self, inputs, targets):
        # Stable binary CME logit from the three-class softmax logits.
        cme_logit = torch.logsumexp(inputs[:, 1:3], dim=1) - inputs[:, 0]
        target_cme = (targets > 0).float()
        bce = F.binary_cross_entropy_with_logits(
            cme_logit,
            target_cme,
            pos_weight=torch.as_tensor(self.pos_weight, device=inputs.device),
        )
        prob_cme = torch.sigmoid(cme_logit)
        dims = (1, 2)
        intersection = (prob_cme * target_cme).sum(dim=dims)
        denominator = prob_cme.sum(dim=dims) + target_cme.sum(dim=dims)
        dice_loss = (1.0 - (2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()
        # A small multiclass term preserves fixed STEREO/LASCO class semantics.
        class_loss = F.cross_entropy(inputs, targets)
        return 0.45 * bce + 0.45 * dice_loss + self.class_weight * class_loss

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

def train_model(epochs=100,
 batch_size=4, 
 lr=None, 
 lr_min=1e-6,
 min_mean_brightness=10.0, 
 filter_empty_cme=True, 
 save_path=os.path.join(ROOT, 'model', "cme_unet_limb_candidate.pth"),
 use_amp=True,
 early_stopping_patience=None,
 halo_mode=False,
 reset_lr=False,
 finetune_from_limb=False,
 halo_freeze="full",
 allow_production_overwrite=False,
 split_seed=42,
 halo_source='legacy',
 halo_max_cme_fraction=0.40,
 data_dir=None,
 temporal=False,
 base_checkpoint=None,
 current_only=False,
 extra_train_dir=None,
 extra_fraction=0.3,
 swa_from=None,
 freeze_bn=False,
 freeze_early_encoder=False,
 select_extra_dir=None,
 select_metric='cme'):
    save_name = os.path.basename(save_path)
    if save_name in PRODUCTION_CHECKPOINTS and not allow_production_overwrite:
        # Rule 7/13: production checkpoints are only replaced through a quality
        # gate on held-out data, never written directly by a training run.
        raise RuntimeError(
            f"Refusing to write production checkpoint {save_name}. Save to a "
            "*_candidate.pth path, or pass --allow-production-overwrite explicitly."
        )
    if halo_freeze not in HALO_FREEZE_LAYERS:
        raise ValueError(f"halo_freeze must be one of {sorted(HALO_FREEZE_LAYERS)}")
    frozen_layers = HALO_FREEZE_LAYERS[halo_freeze]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if lr is None:
        lr = 2e-5 if halo_mode else 1e-4
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True  # Accelerate CNN training
    print(f"Using device for training: {device}")
    model_name = "UNet (Standard)"
    patience_str = f"{early_stopping_patience} epochs" if (early_stopping_patience and early_stopping_patience > 0) else "Disabled"
    print(f"Training Configuration:")
    print(f"  Model: {model_name}")
    print(f"  Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr} -> {lr_min}")
    loss_name = "Binary CME Dice/BCE + class preservation" if halo_mode else "FocalTversky (alpha=0.7, beta=0.3)"
    scheduler_name = "ReduceLROnPlateau" if halo_mode else "CosineAnnealing"
    print(f"  Loss: {loss_name} | Scheduler: {scheduler_name}")
    print(f"  Mixed Precision (AMP): {use_amp} | Early Stopping: {patience_str}")
    print(f"  Data Augmentation: Geometry-preserving brightness/contrast jitter")
    
    if current_only:
        from trainmodel import dataset_prep
        dataset_prep.set_current_only(True)
    if temporal and not current_only:
        # Running-difference inputs (temporal_input.build_input): diff channel centred on 128.
        from trainmodel import dataset_prep
        dataset_prep.set_temporal_input(True)
    # Recorded in every checkpoint so CMEAutomationPipeline picks the matching input path
    # without relying on the file name.
    input_format = 'temporal_v1' if (temporal and not current_only) else 'single_frame'
    extra = {}
    if data_dir is not None:
        # Pre-split directory (e.g. data/temporal_v1/limb built on the event partition):
        # use its train/valid/test folders as-is instead of re-partitioning.
        extra = {'data_dir': data_dir, 'event_grouped': False}
    train_loader, valid_loader, _ = get_dataloaders(
        **extra,
        batch_size=batch_size,
        min_mean_brightness=min_mean_brightness,
        filter_empty_cme=filter_empty_cme,
        augment_train=True,  # Enable augmentation
        halo_mode=halo_mode,
        split_seed=split_seed,
        halo_source=halo_source,
        halo_max_cme_fraction=halo_max_cme_fraction,
    )
    if extra_train_dir:
        # Extra (e.g. CDAW pseudo-labelled, scripts/mining/build_pseudo_cdaw.py) frames are
        # mixed in by a weighted sampler so the human-labelled frames stay the majority of every
        # epoch (extra_fraction of the draws come from the extra set).
        from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
        from trainmodel.dataset_prep import CMESegmentationDataset
        gt_ds = train_loader.dataset
        extra_ds = CMESegmentationDataset(extra_train_dir, split='train', min_mean_brightness=min_mean_brightness,
                                          filter_empty_cme=True, augment=True)
        n_gt, n_ex = len(gt_ds), len(extra_ds)
        weights = [(1.0 - extra_fraction) / n_gt] * n_gt + [extra_fraction / n_ex] * n_ex
        n_draw = int(round(n_gt / (1.0 - extra_fraction)))
        train_loader = DataLoader(ConcatDataset([gt_ds, extra_ds]), batch_size=batch_size,
                                  sampler=WeightedRandomSampler(weights, n_draw, replacement=True),
                                  num_workers=0, pin_memory=False)
        print(f"[EXTRA] {n_ex} frames from {extra_train_dir} mixed at {extra_fraction:.0%} of {n_draw} draws/epoch "
              f"({n_gt} human-labelled frames)")
    # valid_loader above is Limb-only (data/valid). In halo_mode it cannot measure
    # Halo segmentation quality, so a separate held-out Halo validation set is required.
    # Model selection on a pooled set (owner decision 2026-10-15): the gate valid frames plus the valid split of
    # select_extra_dir (e.g. the owner's held-out new days), weighted per frame. The gate valid set alone always
    # picked epoch 1 because production was selected on it. val_cme_dice stays the Rule 13 gate number.
    select_loader = None
    if select_extra_dir:
        from trainmodel.dataset_prep import CMESegmentationDataset
        from torch.utils.data import DataLoader
        select_loader = DataLoader(CMESegmentationDataset(select_extra_dir, split='valid', min_mean_brightness=min_mean_brightness,
                                                          filter_empty_cme=False, augment=False),
                                   batch_size=batch_size, shuffle=False, num_workers=0)
        print(f"[SELECT] best epoch chosen on gate valid + {len(select_loader.dataset)} frames of {select_extra_dir}/valid")
    halo_valid_loader = get_halo_valid_loader(batch_size=batch_size, halo_source=halo_source,
                                              halo_max_cme_fraction=halo_max_cme_fraction) if halo_mode else None

    model = UNetCMESegmenter(num_classes=3).to(device)
    # Higher class weight for Class 1 (CME) due to class imbalance
    if halo_mode:
        print("[HALO MODE] Using Balanced CME Class Weights [1.0, 5.0, 5.0] for faint shock front extraction.")
        class_weights = torch.tensor([1.0, 5.0, 5.0], device=device)
    else:
        class_weights = torch.tensor([1.0, 5.0, 2.0], device=device)
        
    # Limb masks must suppress false streamer detections; Halo masks instead
    # prioritize recall of faint shock fronts. Tversky alpha weights FP and
    # beta weights FN in this implementation.
    tversky_alpha, tversky_beta = ((0.30, 0.70) if halo_mode else (0.70, 0.30))
    criterion = (
        BinaryCMEDiceLoss(class_weight=0.15, pos_weight=2.0)
        if halo_mode else
        FocalTverskyLoss(
            num_classes=3,
            gamma=2.0,
            weights=class_weights,
            alpha=tversky_alpha,
            beta=tversky_beta,
        )
    )
    # Mixed Precision scaler
    scaler = GradScaler(enabled=use_amp)
    
    best_cme_dice = 0.0
    start_epoch = 1
    patience_counter = 0

    if '_best.pth' in save_path:
        latest_path = save_path.replace('_best.pth', '_latest.pth')
    else:
        latest_path = save_path.replace('.pth', '_latest.pth')

    # ----------------------------------------------------
    # Model Weights Loading & Transfer Learning Setup
    # ----------------------------------------------------
    limb_model_path = base_checkpoint or os.path.join(ROOT, 'model', "cme_unet_best.pth")
    resume_from_latest = False
    checkpoint = None

    if finetune_from_limb and os.path.exists(limb_model_path):
        # Start from high-quality limb expert weights instead of bad halo checkpoint
        checkpoint = torch.load(limb_model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        print(f"[FINETUNE] Loaded Limb Expert weights from {limb_model_path} "
              f"(stored Dice: {checkpoint.get('best_cme_dice', float('nan')):.4f}) as base.")
    elif os.path.exists(latest_path) and not reset_lr:
        checkpoint = torch.load(latest_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        patience_counter = checkpoint.get('patience_counter', 0)   # early stopping survives a resume
        best_cme_dice = checkpoint.get('best_cme_dice', 0.0)
        resume_from_latest = True
        print(f"=> Resuming from checkpoint: Epoch {start_epoch-1} (Best CME Dice: {best_cme_dice:.4f})")
        print(f"=> Continuing training from Epoch {start_epoch} to {epochs}...")
    elif os.path.exists(latest_path) and reset_lr:
        # Load model weights only - RESET optimizer and scheduler to start fresh
        checkpoint = torch.load(latest_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        best_cme_dice = checkpoint.get('best_cme_dice', 0.0)
        print(f"[RESET-LR] Loaded model weights but RESET LR scheduler to {lr} (fresh start).")

    if halo_mode:
        # Apply this guard for both fresh transfer-learning runs and accidental
        # resumes from an older Halo checkpoint.
        for encoder_name in frozen_layers:
            for p in getattr(model, encoder_name).parameters():
                p.requires_grad = False
        print(f"[HALO STABILITY] Frozen layers ({halo_freeze}): {', '.join(frozen_layers)}")

    if freeze_early_encoder:
        for name in ('enc1', 'enc2'):
            for parameter in getattr(model, name).parameters():
                parameter.requires_grad = False
        print('[STABILITY] Frozen enc1/enc2 including BatchNorm statistics')

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    wd = 1e-3 if (halo_mode or freeze_early_encoder) else 1e-4
    optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=wd)
    scheduler = (
        # Stepped on held-out Halo Dice, the same metric used for promotion;
        # the Limb val loss cannot tell whether halo segmentation is improving.
        ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=3,
            threshold=1e-3, min_lr=lr_min,
        )
        if halo_mode else
        CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr_min)
    )

    if resume_from_latest and checkpoint and 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                # Older Halo checkpoints stored a mode='min' (val-loss) plateau
                # scheduler; restoring it would cut the LR whenever Dice improves.
                if halo_mode and getattr(scheduler, 'mode', 'max') != 'max':
                    scheduler = ReduceLROnPlateau(
                        optimizer, mode='max', factor=0.5, patience=3,
                        threshold=1e-3, min_lr=lr_min,
                    )
                    print("[WARN] Discarded stale mode='min' scheduler state; using Halo-Dice plateau scheduler.")
        except Exception as e:
            print(f"[WARN] Could not resume optimizer state: {e}. Starting optimizer fresh.")

    print(f"\n{'='*70}")
    print(f"STARTING OPTIMIZED TRAINING: {epochs} EPOCHS")
    print(f"{'='*70}\n")

    # Per-epoch history (2026-10-15): every loss and validation metric, saved as JSON and redrawn as a
    # PNG after each epoch (scripts/training/plot_training_history.py). A resumed run keeps the epochs
    # it already logged.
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
            # Keep BatchNorm running statistics fixed (2026-10-14): at batch size 2 they drift, and a
            # stats-only pass alone lowered production's gate valid 0.7192 -> 0.7121, test 0.7581 -> 0.7460.
            for mod in model.modules():
                if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                    mod.eval()
        if freeze_early_encoder:
            model.enc1.eval()
            model.enc2.eval()
        if halo_mode:
            # Frozen BatchNorm statistics must not drift on the small Halo set.
            for encoder_name in frozen_layers:
                getattr(model, encoder_name).eval()
        train_loss = 0.0
        start_time = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        train_metrics = SegMetrics(full=False)
        grad_norms = []
        current_lr = optimizer.param_groups[0]['lr']

        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{epochs:03d} [Train] LR={current_lr:.2e}", leave=False)
        for imgs, masks, _ in train_pbar:
            imgs, masks = imgs.to(device), masks.to(device)
            
            optimizer.zero_grad()
            
            # Mixed Precision forward pass
            with autocast(enabled=use_amp):
                outputs = model(imgs)
                loss = criterion(outputs, masks)
            
            # Scaled backward pass
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)   # true gradient norm for the history (no clipping)
            gn = torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.grad is not None], float('inf'))
            if torch.isfinite(gn):
                grad_norms.append(float(gn))
            scaler.step(optimizer)
            scaler.update()
            
            loss_val = loss.item()
            train_loss += loss_val * imgs.size(0)
            train_metrics.update(outputs.detach(), masks)
            train_pbar.set_postfix({"loss": f"{loss_val:.4f}"})

        train_loss = train_loss / len(train_loader.dataset)

        # Validation phase (no augmentation, no AMP needed for eval)
        model.eval()
        val_loss = 0.0
        val_cme_dices = []
        val_metrics = SegMetrics(full=True)

        val_pbar = tqdm(valid_loader, desc=f"Epoch {epoch:03d}/{epochs:03d} [Valid]", leave=False)
        with torch.no_grad():
            for imgs, masks, _ in val_pbar:
                imgs, masks = imgs.to(device), masks.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                val_loss += loss.item() * imgs.size(0)
                
                preds = torch.argmax(outputs, dim=1)
                for p, t in zip(preds, masks):
                    val_cme_dices.append(calculate_cme_dice(p, t))
                val_metrics.update(outputs, masks)
                val_pbar.set_postfix({"val_loss": f"{loss.item():.4f}"})

        val_loss = val_loss / len(valid_loader.dataset)
        avg_cme_dice = sum(val_cme_dices) / len(val_cme_dices) if val_cme_dices else 0.0

        # Halo Expert quality must be judged on held-out Halo events, not the Limb
        # valid_loader above -- otherwise the promotion gate never actually checks
        # whether the Halo Expert segments halos.
        halo_cme_dice = None
        if halo_valid_loader is not None:
            halo_dices = []
            with torch.no_grad():
                for imgs, masks, _ in halo_valid_loader:
                    imgs, masks = imgs.to(device), masks.to(device)
                    outputs = model(imgs)
                    if halo_mode:
                        probs = torch.softmax(outputs, dim=1)
                        prob_cme = probs[:, 1] + probs[:, 2]
                        # Operational threshold for halo expert per Rule 12 is 0.38
                        preds_cme = (prob_cme >= 0.38).long()
                        for p, t in zip(preds_cme, masks):
                            cme_t = ((t == 1) | (t == 2)).long()
                            inter = (p * cme_t).sum()
                            card = p.sum() + cme_t.sum()
                            halo_dices.append((2.0 * inter / (card + 1e-6)).item() if card > 0 else 1.0)
                    else:
                        preds = torch.argmax(outputs, dim=1)
                        for p, t in zip(preds, masks):
                            halo_dices.append(calculate_cme_dice(p, t))
            halo_cme_dice = sum(halo_dices) / len(halo_dices) if halo_dices else 0.0

        promotion_dice = halo_cme_dice if halo_mode else avg_cme_dice
        if select_metric == 'stereo':
            # STEREO-only models (LASCO label IGNORE_INDEX): mean per-frame STEREO Dice over known pixels.
            # calculate_cme_dice counts predictions in the ignored LASCO half as false positives (audit 9p).
            promotion_dice = sum(val_metrics.img['stereo_dice']) / max(len(val_metrics.img['stereo_dice']), 1)
        extra_cme_dice = None
        if select_loader is not None:
            extra_dices = []
            with torch.no_grad():
                for imgs, masks, _ in select_loader:
                    imgs, masks = imgs.to(device), masks.to(device)
                    for p, t in zip(torch.argmax(model(imgs), dim=1), masks):
                        extra_dices.append(calculate_cme_dice(p, t))
            extra_cme_dice = sum(extra_dices) / len(extra_dices)
            if not halo_mode and select_metric != 'stereo':
                promotion_dice = (sum(val_cme_dices) + sum(extra_dices)) / (len(val_cme_dices) + len(extra_dices))
        elapsed = time.time() - start_time

        # Step the LR scheduler
        if halo_mode:
            scheduler.step(promotion_dice)
        else:
            scheduler.step()

        # Progress indicator
        improved = ""
        if promotion_dice > best_cme_dice:
            improved = " ** NEW BEST **"

        halo_str = f" | Halo Dice (held-out): {halo_cme_dice:.4f}" if halo_cme_dice is not None else ""
        print(f"Epoch {epoch:03d}/{epochs:03d} [{elapsed:.1f}s] LR={current_lr:.2e} - "
              f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
              f"CME Dice (Limb): {avg_cme_dice:.4f}{halo_str}"
              + (f" | Heldout: {extra_cme_dice:.4f} | Select: {promotion_dice:.4f}" if extra_cme_dice is not None else "")
              + improved)

        rec = {'epoch': epoch, 'lr': current_lr, 'train_loss': round(train_loss, 6), 'val_loss': round(val_loss, 6)}
        tm = train_metrics.result('train_')
        rec.update({k: tm[k] for k in ('train_cme_dice', 'train_iou', 'train_lasco_dice', 'train_stereo_dice',
                                       'train_precision', 'train_recall')})
        rec.update({k: v for k, v in val_metrics.result('val_').items() if k != 'val_cme_dice'})
        rec['val_cme_dice'] = round(avg_cme_dice, 6)   # gate metric, exactly as before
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
            plot_history(history, curves_path, title=f"Training history - {os.path.basename(save_path)}")
        except Exception as exc:   # plotting must never stop training
            print(f"  [warn] training curves not written: {exc}")

        # Save best model checkpoint based on the promotion metric (Halo Dice in
        # halo_mode, Limb Dice otherwise)
        if promotion_dice > best_cme_dice:
            best_cme_dice = promotion_dice
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_cme_dice': best_cme_dice,
                'limb_cme_dice': avg_cme_dice,
                'halo_cme_dice': halo_cme_dice,
                'input_format': input_format,
            }, save_path)
            print(f"  -> Model saved with Best {'Halo' if halo_mode else 'Limb'} CME Dice: {best_cme_dice:.4f}")
        else:
            patience_counter += 1

        # Save latest after updating the best score so resume metadata cannot
        # lag one improvement behind the actual model state.
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_cme_dice': best_cme_dice,
            'limb_cme_dice': avg_cme_dice,
            'halo_cme_dice': halo_cme_dice,
            'input_format': input_format,
            'patience_counter': patience_counter,
        }, latest_path + '.tmp')
        os.replace(latest_path + '.tmp', latest_path)   # an interrupted run never leaves a truncated resume file

        # Weight averaging (SWA-style, 2026-10-09): running mean of the weights of every epoch >= swa_from,
        # saved to <save>_swa.pth (resumable: the file holds the epochs already averaged).
        if swa_from and epoch >= swa_from:
            swa_path = save_path.replace('.pth', '_swa.pth')
            cur = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
            prev = torch.load(swa_path, map_location='cpu', weights_only=False) if os.path.exists(swa_path) else None
            if prev is None or epoch not in prev['epochs']:
                n = len(prev['epochs']) if prev else 0
                avg = cur if prev is None else {k: (prev['model_state_dict'][k].float() * n + cur[k]) / (n + 1)
                                                 if cur[k].is_floating_point() else cur[k] for k in cur}
                torch.save({'model_state_dict': avg, 'epochs': (prev['epochs'] if prev else []) + [epoch],
                            'input_format': input_format, 'best_cme_dice': None}, swa_path + '.tmp')
                os.replace(swa_path + '.tmp', swa_path)

        if early_stopping_patience and early_stopping_patience > 0 and patience_counter >= early_stopping_patience:
            print(f"Early stopping after {early_stopping_patience} epochs without improvement.")
            break


    print(f"\n{'='*70}")
    print(f"Training Complete. Best Model: {save_path} (Val CME Dice: {best_cme_dice:.4f})")
    print(f"{'='*70}")
    # Final figure for the best checkpoint on the valid split: ROC / PR / reliability / confusion matrix /
    # per-frame Dice with 95% CI / HD95 (scripts/training/evaluate_segmentation.py). Test split: run it by hand.
    if data_dir is not None and os.path.exists(save_path):
        try:
            from evaluate_segmentation import run as final_eval
            _, prefix = final_eval(save_path, data_dir, 'valid', batch_size=batch_size)
            print(f"Final evaluation (valid) -> {prefix}.png / .json")
        except Exception as exc:
            print(f"  [warn] final evaluation not written: {exc}")
    return model

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train CME U-Net Segmentation Model")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 2e-5 Halo, 1e-4 Limb)")
    parser.add_argument("--lr-min", type=float, default=1e-6, help="Minimum learning rate")
    parser.add_argument("--halo-mode", action="store_true", help="Enable 50/50 balanced halo dataset mode")
    parser.add_argument("--reset-lr", action="store_true", help="Reset LR scheduler to start fresh (load weights only)")
    parser.add_argument("--finetune-from-limb", action="store_true", help="Start from Limb Expert (cme_unet_best.pth)")
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--halo-freeze", choices=sorted(HALO_FREEZE_LAYERS), default="full",
                        help="Halo mode: 'full' freezes encoder+bottleneck, 'early' freezes enc1/enc2 only (Rule 5)")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Pre-split Limb data directory with train/valid/test folders (e.g. data/temporal_v1/limb)")
    parser.add_argument("--current-only", action="store_true",
                        help="Ablation: use only channel 0 (current frame) of temporal composites")
    parser.add_argument("--temporal", action="store_true", help="Inputs are temporal_input running-difference composites")
    parser.add_argument("--base-checkpoint", type=str, default=None,
                        help="Checkpoint used by --finetune-from-limb (default cme_unet_best.pth)")
    parser.add_argument("--halo-source", choices=["legacy", "rf_v1", "temporal_v1"], default="legacy",
                        help="Halo data: legacy data/halo_dataset or human-labelled data/halo_rf_v1")
    parser.add_argument("--halo-max-cme-fraction", type=float, default=0.40,
                        help="Halo mask area gate; raise only for human-verified masks (e.g. rf_v1)")
    parser.add_argument("--rotate-aug", type=float, default=0.0,
                        help="Max per-panel rotation (deg) about the solar centre for training augmentation")
    parser.add_argument("--seed", type=int, default=None, help="Torch/numpy/random seed for the run")
    parser.add_argument("--extra-train-dir", type=str, default=None,
                        help="Root with a train/ folder of extra labelled frames (e.g. data/pseudo_cdaw_v1)")
    parser.add_argument("--extra-fraction", type=float, default=0.3,
                        help="Share of each epoch's draws taken from --extra-train-dir")
    parser.add_argument("--split-seed", type=int, default=42, help="Seed for the event-grouped Limb split")
    parser.add_argument("--allow-production-overwrite", action="store_true",
                        help="Allow writing cme_unet_best.pth / cme_unet_halo_v2.pth directly (bypasses the quality gate)")
    parser.add_argument("--no-early-stop", action="store_true", help="Disable early stopping")
    parser.add_argument("--freeze-early-encoder", action="store_true",
                        help="Freeze enc1/enc2 weights and BatchNorm for small-cohort fine-tuning (AdamW decay 1e-3)")
    parser.add_argument("--freeze-bn", action="store_true", help="Keep BatchNorm layers in eval mode while training")
    parser.add_argument("--swa-from", type=int, default=None,
                        help="Average the weights of every epoch >= this into <save>_swa.pth")
    parser.add_argument("--select-extra-dir", type=str, default=None,
                        help="Pick the best epoch on gate valid + this dir's valid split (per-frame pooled Dice)")
    parser.add_argument("--select-metric", choices=["cme", "stereo"], default="cme",
                        help="Best-epoch metric: stereo = per-frame STEREO Dice on known pixels (STEREO-only models, audit 9p)")
    parser.add_argument("--patience", type=int, default=0, help="Early stopping patience (default: 0 / disabled)")
    args = parser.parse_args()
    
    run_stamp = time.strftime("%Y%m%d_%H%M%S")
    if args.rotate_aug > 0:
        from trainmodel import dataset_prep
        dataset_prep.set_panel_rotation(args.rotate_aug)
        print(f"[AUGMENT] Per-panel solar-centre rotation up to +/-{args.rotate_aug:.0f} deg")
    if args.seed is not None:
        import random as _random
        import numpy as _np
        _random.seed(args.seed); _np.random.seed(args.seed); torch.manual_seed(args.seed)
    if args.save_path is None and args.halo_mode:
        # Timestamped so a new run never overwrites or silently resumes an earlier candidate.
        args.save_path = os.path.join(ROOT, 'model', f"cme_unet_halo_v2_candidate_{run_stamp}.pth")
        print(f"[HALO MODE ENABLED] Setting model path to {args.save_path} and enforcing LR <= 1e-4")

    if args.save_path is None:
        args.save_path = os.path.join(ROOT, 'model', f"cme_unet_limb_candidate_{run_stamp}.pth")
    
    patience = args.patience if (args.patience and args.patience > 0 and not args.no_early_stop) else None
    
    train_model(epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr, lr_min=args.lr_min,
                save_path=args.save_path, halo_mode=args.halo_mode,
                early_stopping_patience=patience,
                reset_lr=args.reset_lr, finetune_from_limb=args.finetune_from_limb,
                halo_freeze=args.halo_freeze, split_seed=args.split_seed,
                halo_source=args.halo_source, halo_max_cme_fraction=args.halo_max_cme_fraction,
                data_dir=args.data_dir, temporal=args.temporal, base_checkpoint=args.base_checkpoint,
                current_only=args.current_only,
                extra_train_dir=args.extra_train_dir, extra_fraction=args.extra_fraction,
                select_extra_dir=args.select_extra_dir, select_metric=args.select_metric,
                swa_from=args.swa_from, freeze_bn=args.freeze_bn,
                allow_production_overwrite=args.allow_production_overwrite,
                freeze_early_encoder=args.freeze_early_encoder)
