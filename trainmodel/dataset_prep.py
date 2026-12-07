
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import zipfile
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import random
import re
import torchvision.transforms.functional as TF
from datetime import datetime, timedelta

ZIP_PATH = os.path.join(ROOT, "data/source_archives/CME.v1-cme_yolo_v1.png-mask-semantic (1).zip")
EXTRACT_DIR = os.path.join(ROOT, "data")

def extract_dataset(zip_path=ZIP_PATH, extract_dir=EXTRACT_DIR):
    train_dir = os.path.join(extract_dir, 'train')
    if not os.path.exists(train_dir):
        print(f"Extracting {zip_path} to {extract_dir}...")
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print("Extraction complete!")
    else:
        print(f"Dataset directory {train_dir} already exists.")

# Max angle (deg) for rotating each panel about its own solar centre during training
# augmentation; 0 disables it. Rotation about the Sun centre is a physical symmetry of
# a coronagraph view (PA shifts, geometry and panel order are preserved).
PANEL_ROTATION_DEG = 0.0


# Running-difference inputs (temporal_input.build_input): channel 1 is centred on 128, so
# photometric jitter must scale it about 128 and rotation must pad it with 128.
TEMPORAL_INPUT = False


def set_temporal_input(enabled):
    global TEMPORAL_INPUT
    TEMPORAL_INPUT = bool(enabled)


# Ablation: feed only the current frame (channel 0 replicated) of a temporal composite, to
# measure what the running-difference channel adds on identical frames and renderings.
CURRENT_ONLY = False


def set_current_only(enabled):
    global CURRENT_ONLY
    CURRENT_ONLY = bool(enabled)


def _maybe_current_only(img_pil):
    if not CURRENT_ONLY:
        return img_pil
    c0 = np.asarray(img_pil)[..., 0]
    return Image.fromarray(np.dstack([c0, c0, c0]))


def _photometric(img_pil, lo, hi):
    if not TEMPORAL_INPUT:
        img_pil = TF.adjust_brightness(img_pil, random.uniform(lo, hi))
        return TF.adjust_contrast(img_pil, random.uniform(lo, hi))
    gain = random.uniform(lo, hi)
    a = np.asarray(img_pil, dtype=np.float32).copy()
    a[..., 0] *= gain
    a[..., 2] *= gain
    a[..., 1] = 128.0 + (a[..., 1] - 128.0) * gain
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def set_panel_rotation(max_deg):
    global PANEL_ROTATION_DEG
    PANEL_ROTATION_DEG = float(max_deg)


def _rotate_panels(img_pil, mask_pil):
    if PANEL_ROTATION_DEG <= 0:
        return img_pil, mask_pil
    angle = random.uniform(-PANEL_ROTATION_DEG, PANEL_ROTATION_DEG)
    w, h = img_pil.size
    mid = w // 2
    img_out, mask_out = img_pil.copy(), mask_pil.copy()
    for x0 in (0, mid):
        box = (x0, 0, x0 + mid, h)
        fill = [0, 128, 0] if TEMPORAL_INPUT else 0
        img_out.paste(TF.rotate(img_pil.crop(box), angle, interpolation=TF.InterpolationMode.BILINEAR, fill=fill), box)
        mask_out.paste(TF.rotate(mask_pil.crop(box), angle, interpolation=TF.InterpolationMode.NEAREST, fill=0), box)
    return img_out, mask_out


class CMESegmentationDataset(Dataset):
    def __init__(self, root_dir, split='train', img_size=(1024, 512), min_mean_brightness=10.0, min_std_brightness=5.0, filter_empty_cme=False, transform=None, augment=False):
        self.split_dir = os.path.join(root_dir, split)
        self.img_size = img_size
        self.transform = transform
        self.augment = augment  # Enable online data augmentation
        
        # Get list of images and matching masks
        all_files = os.listdir(self.split_dir)
        raw_mask_files = sorted([f for f in all_files if f.endswith('_mask.png')])
        
        self.mask_files = []
        self.image_files = []
        self.filtered_count = 0
        
        for mask_f in tqdm(raw_mask_files, desc=f"[{split.upper()}] Loading dataset", unit="img", leave=False):
            img_base = mask_f[:-9]  # strip '_mask.png'
            img_f = img_base + '.jpg'
            if not os.path.exists(os.path.join(self.split_dir, img_f)):
                img_f = img_base + '.png'
                
            img_path = os.path.join(self.split_dir, img_f)
            mask_path = os.path.join(self.split_dir, mask_f)
            
            # Read image to check brightness quality (filter out black/corrupted images)
            try:
                img_obj = Image.open(img_path)
                img_arr = np.array(img_obj)
                mean_b = np.mean(img_arr)
                std_b = np.std(img_arr)
                
                # Check for black/corrupted image
                if mean_b < min_mean_brightness or std_b < min_std_brightness:
                    self.filtered_count += 1
                    continue
                    
                if filter_empty_cme:
                    mask_obj = Image.open(mask_path)
                    mask_arr = np.array(mask_obj)
                    if not np.isin(mask_arr, [1, 2]).any():
                        self.filtered_count += 1
                        continue
            except Exception as e:
                print(f"Error reading {img_f}: {e}, skipping.")
                self.filtered_count += 1
                continue

            self.mask_files.append(mask_f)
            self.image_files.append(img_f)
            
        aug_str = " [Augmentation ON]" if self.augment else ""
        print(f"[{split.upper()}] Dataset loaded: {len(self.image_files)} valid images (Filtered out {self.filtered_count} black/empty samples){aug_str}")

    def _apply_augmentation(self, img_pil, mask_pil):
        # Vertical flip (North-South reflection, p=0.5):
        # Preserves Left=STEREO, Right=LASCO horizontal panel assignment and solar centers (cy=256)
        if random.random() > 0.5:
            img_pil = TF.vflip(img_pil)
            mask_pil = TF.vflip(mask_pil)
        img_pil, mask_pil = _rotate_panels(img_pil, mask_pil)

        # Color jitter (image only, p=0.5). The mask remains unchanged.
        if random.random() > 0.5:
            # Brightness/contrast +/- 20% (temporal inputs: gain about the diff zero level)
            img_pil = _photometric(img_pil, 0.8, 1.2)
        
        return img_pil, mask_pil

    def __len__(self):
        return len(self.mask_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.split_dir, self.image_files[idx])
        mask_path = os.path.join(self.split_dir, self.mask_files[idx])

        # Read image (un-squeeze to 1024x512 if legacy 512x512)
        img = Image.open(img_path).convert('RGB')
        img = _maybe_current_only(img.resize(self.img_size, Image.BILINEAR))
        
        # Read mask
        mask = Image.open(mask_path).convert('L')
        mask = mask.resize(self.img_size, Image.NEAREST)
        
        # Apply augmentation if enabled (training only)
        if self.augment:
            img, mask = self._apply_augmentation(img, mask)
        
        # Convert to tensors
        img_np = np.array(img, dtype=np.float32) / 255.0  # Normalize [0, 1]
        img_tensor = torch.tensor(img_np).permute(2, 0, 1)  # HWC to CHW

        mask_np = np.array(mask, dtype=np.int64)
        mask_tensor = torch.tensor(mask_np, dtype=torch.long)

        return img_tensor, mask_tensor, self.image_files[idx]

# Event dates (YYYYMMDD) held out of Halo training and reserved for validation.
# Split at the event level (not frame level) since frames from the same storm
# are near-duplicates a few minutes apart and would leak across train/valid.
HALO_VALID_EVENTS = ['20170906', '20230421']

def _halo_event_id(filename):
    parts = filename.split('_')
    return parts[2] if len(parts) > 2 else None

class HaloDatasetLoader(Dataset):
    def __init__(self, halo_dir, img_size=(1024, 512), transform=None, augment=False,
                 exclude_events=None, only_events=None, max_cme_fraction=0.40,
                 enforce_quality=True):
        if os.path.isdir(os.path.join(halo_dir, 'images')):
            self.img_dir = os.path.join(halo_dir, 'images')
            self.mask_dir = os.path.join(halo_dir, 'masks')
        else:
            # Flat split directory (image and _mask.png side by side), e.g. data/halo_rf_v1/train
            self.img_dir = self.mask_dir = halo_dir
        self.img_size = img_size
        self.augment = augment
        all_files = sorted([f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png')) and not f.endswith('_mask.png')])

        if only_events is not None:
            self.files = [f for f in all_files if _halo_event_id(f) in only_events]
        elif exclude_events is not None:
            self.files = [f for f in all_files if _halo_event_id(f) not in exclude_events]
        else:
            self.files = all_files

        if enforce_quality:
            accepted_files = []
            rejected_files = []
            for filename in self.files:
                base_name, _ = os.path.splitext(filename)
                mask_path = os.path.join(self.mask_dir, base_name + '_mask.png')
                if not os.path.exists(mask_path):
                    rejected_files.append((filename, 'missing mask'))
                    continue
                mask_array = np.array(Image.open(mask_path).convert('L'))
                cme_fraction = float(np.isin(mask_array, [1, 2]).mean())
                if cme_fraction > max_cme_fraction:
                    rejected_files.append((filename, f'CME fraction {cme_fraction:.3f}'))
                    continue
                accepted_files.append(filename)
            self.files = accepted_files
            if rejected_files:
                print(
                    f"[HALO MASK QUALITY] Rejected {len(rejected_files)} masks "
                    f"above CME fraction {max_cme_fraction:.2f} or missing."
                )
            if not self.files:
                raise RuntimeError(
                    "No Halo masks passed the quality gate. Generate candidate masks, "
                    "review their overlays, and promote only verified masks before training."
                )

    def __len__(self):
        return len(self.files)
        
    def __getitem__(self, idx):
        img_f = self.files[idx]
        img_path = os.path.join(self.img_dir, img_f)
        base_name, _ = os.path.splitext(img_f)
        mask_f = base_name + '_mask.png'
        mask_path = os.path.join(self.mask_dir, mask_f)
        
        img = Image.open(img_path).convert('RGB')
        img = _maybe_current_only(img.resize(self.img_size, Image.BILINEAR))
        
        mask = Image.open(mask_path).convert('L')
        mask = mask.resize(self.img_size, Image.NEAREST)
        
        if self.augment:
            # Vertical flip (North-South reflection, p=0.5):
            # Preserves Left=STEREO, Right=LASCO horizontal panel assignment and solar centers (cy=256)
            if random.random() > 0.5:
                img = TF.vflip(img)
                mask = TF.vflip(mask)
            img, mask = _rotate_panels(img, mask)

            # Photometric augmentation (p=0.5)
            if random.random() > 0.5:
                img = _photometric(img, 0.85, 1.15)
                
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.tensor(img_np).permute(2, 0, 1)
        mask_np = np.array(mask, dtype=np.int64)
        mask_tensor = torch.tensor(mask_np, dtype=torch.long)
        return img_tensor, mask_tensor, img_f


def _observation_event_id(filename):
    match = re.search(r'(20\d{6})_\d{4,6}', filename)
    if not match:
        raise ValueError(f"Cannot extract event id from dataset filename {filename!r}")
    return match.group(1)


def _observation_time(filename):
    match = re.search(r'(20\d{6})_(\d{4})\d{0,2}', filename)
    if not match:
        raise ValueError(f"Cannot extract observation time from dataset filename {filename!r}")
    return datetime.strptime(match.group(1) + match.group(2), '%Y%m%d%H%M')


# Consecutive observing dates closer than this are one CME event (e.g. a CME that
# crosses midnight) and must stay in the same partition.
EVENT_MERGE_GAP = timedelta(hours=12)


def _event_groups(datasets):
    times = sorted({
        _observation_time(filename)
        for dataset in datasets
        for filename in dataset.image_files
    })
    groups = []
    for t in times:
        if groups and t - groups[-1][-1] < EVENT_MERGE_GAP:
            groups[-1].append(t)
        else:
            groups.append([t])
    return [frozenset(t.strftime('%Y%m%d') for t in group) for group in groups]


def _event_partition(datasets, seed=42, train_fraction=0.70, valid_fraction=0.15):
    groups = sorted(set(_event_groups(datasets)), key=lambda g: sorted(g))
    # A date can only belong to one group once merged; guard against overlaps.
    seen = set()
    for group in groups:
        if seen & group:
            raise RuntimeError(f"Observing date assigned to two events: {sorted(seen & group)}")
        seen |= group
    if len(groups) < 3:
        raise RuntimeError("At least three independent events are required for grouped splitting.")
    random.Random(seed).shuffle(groups)
    train_end = max(1, int(round(len(groups) * train_fraction)))
    valid_count = max(1, int(round(len(groups) * valid_fraction)))
    valid_end = min(len(groups) - 1, train_end + valid_count)
    train_events = set().union(*groups[:train_end])
    valid_events = set().union(*groups[train_end:valid_end])
    test_events = set().union(*groups[valid_end:])
    if not (train_events and valid_events and test_events):
        raise RuntimeError("Event-grouped split produced an empty partition.")
    return train_events, valid_events, test_events


def _subset_for_events(datasets, allowed_events):
    subsets = []
    for dataset in datasets:
        indices = [
            index for index, filename in enumerate(dataset.image_files)
            if _observation_event_id(filename) in allowed_events
        ]
        if indices:
            subsets.append(torch.utils.data.Subset(dataset, indices))
    if not subsets:
        raise RuntimeError(f"No samples found for events: {sorted(allowed_events)}")
    return torch.utils.data.ConcatDataset(subsets)

# Halo training sources. "legacy" is data/halo_dataset with HALO_VALID_EVENTS held out;
# "rf_v1" is the human-labelled Roboflow set rebuilt by
# scripts/mining/prep_halo_rf.py, whose valid/test events are unseen by
# every pre-existing checkpoint.
HALO_SOURCES = ('legacy', 'rf_v1', 'temporal_v1')


def _halo_split_dataset(data_dir, halo_source, split, img_size, augment, max_cme_fraction=0.40):
    if halo_source == 'temporal_v1':
        return HaloDatasetLoader(os.path.join(EXTRACT_DIR, 'temporal_v1', 'halo', split), img_size=img_size,
                                 augment=augment, max_cme_fraction=max_cme_fraction)
    if halo_source == 'rf_v1':
        # Human-drawn masks of genuine full halos can legitimately exceed the 40% area
        # gate, which was designed against bloated pseudo-labels; callers may raise it.
        return HaloDatasetLoader(os.path.join(data_dir, 'halo_rf_v1', split), img_size=img_size,
                                 augment=augment, max_cme_fraction=max_cme_fraction)
    if halo_source != 'legacy':
        raise ValueError(f"halo_source must be one of {HALO_SOURCES}")
    halo_dir = os.path.join(data_dir, 'halo_dataset')
    if split == 'train':
        return HaloDatasetLoader(halo_dir, img_size=img_size, augment=augment, exclude_events=HALO_VALID_EVENTS)
    return HaloDatasetLoader(halo_dir, img_size=img_size, augment=augment, only_events=HALO_VALID_EVENTS)


def get_dataloaders(data_dir=EXTRACT_DIR, batch_size=8, img_size=(1024, 512), min_mean_brightness=10.0, filter_empty_cme=False, augment_train=False, halo_mode=False, event_grouped=True, split_seed=42, halo_source='legacy', halo_max_cme_fraction=0.40):
    if event_grouped:
        source_splits = ('train', 'valid', 'test')
        train_sources = [
            CMESegmentationDataset(
                data_dir, split=split, img_size=img_size,
                min_mean_brightness=min_mean_brightness,
                filter_empty_cme=filter_empty_cme, augment=augment_train,
            )
            for split in source_splits
        ]
        eval_sources = [
            CMESegmentationDataset(
                data_dir, split=split, img_size=img_size,
                min_mean_brightness=min_mean_brightness,
                filter_empty_cme=False, augment=False,
            )
            for split in source_splits
        ]
        train_events, valid_events, test_events = _event_partition(eval_sources, seed=split_seed)
        if train_events & valid_events or train_events & test_events or valid_events & test_events:
            raise RuntimeError("Event leakage detected between train, validation, and test partitions.")
        train_dataset = _subset_for_events(train_sources, train_events)
        valid_dataset = _subset_for_events(eval_sources, valid_events)
        test_dataset = _subset_for_events(eval_sources, test_events)
        print(
            f"[EVENT SPLIT] seed={split_seed} | train={len(train_events)} dates | "
            f"valid={len(valid_events)} dates {sorted(valid_events)} | "
            f"test={len(test_events)} dates {sorted(test_events)}"
        )
    else:
        train_dataset = CMESegmentationDataset(data_dir, split='train', img_size=img_size, min_mean_brightness=min_mean_brightness, filter_empty_cme=filter_empty_cme, augment=augment_train)
        valid_dataset = CMESegmentationDataset(data_dir, split='valid', img_size=img_size, min_mean_brightness=min_mean_brightness, filter_empty_cme=False, augment=False)
        test_dataset = CMESegmentationDataset(data_dir, split='test', img_size=img_size, min_mean_brightness=min_mean_brightness, filter_empty_cme=False, augment=False)

    if halo_mode:
        print("[HALO MODE] Loading Halo dataset for 50/50 balanced fine-tuning...")
        # Assuming halo_dataset structure has 'images' and 'masks' directly, or is a split.
        # Let's create a custom logic to load halo images and masks.
        halo_dataset = _halo_split_dataset(data_dir, halo_source, 'train', img_size, augment_train,
                                           max_cme_fraction=halo_max_cme_fraction)
        print(f"Loaded {len(halo_dataset)} Halo train examples (source={halo_source}) and {len(train_dataset)} Limb examples.")
        
        # Balance dataset to 50/50 by randomly undersampling the majority class
        min_len = min(len(train_dataset), len(halo_dataset))
        train_subset = torch.utils.data.Subset(train_dataset, np.random.choice(len(train_dataset), min_len, replace=False))
        halo_subset = torch.utils.data.Subset(halo_dataset, np.random.choice(len(halo_dataset), min_len, replace=False))
        
        train_dataset = torch.utils.data.ConcatDataset([train_subset, halo_subset])
        print(f"[HALO MODE] Balanced Dataset created: {len(train_dataset)} total examples (50% Limb, 50% Halo)")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    print(f"Loaded datasets: Train={len(train_dataset)}, Valid={len(valid_dataset)}, Test={len(test_dataset)}")
    return train_loader, valid_loader, test_loader

def get_halo_valid_loader(data_dir=EXTRACT_DIR, batch_size=4, img_size=(1024, 512), halo_source='legacy', halo_max_cme_fraction=0.40):
    halo_valid_dataset = _halo_split_dataset(data_dir, halo_source, 'valid', img_size, False,
                                             max_cme_fraction=halo_max_cme_fraction)
    print(f"[HALO VALID] source={halo_source}: {len(halo_valid_dataset)} held-out examples.")
    return DataLoader(halo_valid_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

if __name__ == "__main__":
    extract_dataset()
    train_loader, valid_loader, test_loader = get_dataloaders(augment_train=True)
    for imgs, masks, filenames in train_loader:
        print(f"Sample Batch -> Images: {imgs.shape}, Masks: {masks.shape}")
        print(f"Unique classes in mask batch: {torch.unique(masks).tolist()}")
        break
