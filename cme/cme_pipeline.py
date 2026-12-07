
from pathlib import Path as _Path
import sys as _sys
_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import glob
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib.pyplot as plt

from cme import temporal_input

from trainmodel.train_cme_model import UNetCMESegmenter
from cme.cme_parameters import compute_cme_parameters, calculate_cme_velocity, extract_timestamp_from_filename, get_instrument_scales
from gcs.gcs_model import GCSModel
from gcs.gcs_automation import GCSAutomation, disambiguate_masks_via_epipolar_geometry, get_stereo_ephemeris, filter_small_components

# CME_LIMB_MODEL_PATH lets a session trial a candidate Limb Expert (unset = production).
MODEL_LIMB_PATH = os.environ.get("CME_LIMB_MODEL_PATH", os.path.join(ROOT, 'model', "cme_unet_best.pth"))
# CME_HALO_MODEL_PATH / CME_HALO_TTA let a session trial a candidate Halo Expert
# without touching the production checkpoint (unset = production behaviour).
MODEL_HALO_PATH = os.environ.get("CME_HALO_MODEL_PATH", os.path.join(ROOT, 'model', "cme_unet_halo_v2.pth"))
OUTPUT_DIR = os.path.join(ROOT, "output_results")

# Panel-aware probability thresholds (Rule 9 for Limb, Rule 17 for Halo).
# Kept as module constants so evaluation/calibration can override them.
LIMB_THRESHOLDS = {'stereo': 0.52, 'lasco': 0.48}
HALO_THRESHOLDS = {'stereo': 0.45, 'lasco': 0.40}
# Average the Halo Expert's softmax with a North/South (vertical) flipped pass.
# Vertical flip preserves panel order and solar centres (same symmetry as training).
HALO_TTA = os.environ.get("CME_HALO_TTA", "1") == "1"
# Optional STEREO-panel model for the Limb Expert. The Limb training set has no 2010-2013 frames
# (STEREO-A 90-150 deg from Earth) and misses many STEREO CMEs from that era; a model fine-tuned
# with STEREO-only labels from the Halo training frames (cme_unet_limb_temporal_stereoaug_candidate)
# segments STEREO better but LASCO worse, so it is used for the left (STEREO) panel only.
MODEL_STEREO_PATH = os.environ.get("CME_STEREO_MODEL_PATH", os.path.join(ROOT, 'model', "cme_unet_stereo_panel.pth"))  # "" disables


# Input format is decided by the loaded checkpoints: 'temporal_v1' checkpoints (running-difference
# models, see temporal_input.py) only ever see temporal composites; older checkpoints keep the
# single-frame path. Limb and Halo experts must agree.
def checkpoint_input_format(ckpt, path):
    fmt = ckpt.get('input_format') if isinstance(ckpt, dict) else None
    if fmt:
        return fmt
    return 'temporal_v1' if 'temporal' in os.path.basename(str(path)).lower() else 'single_frame'


def _load_checkpoint(path, device):
    # torch older than 2.4 has no weights_only argument.
    # torch 2.6 turns weights_only on by default and refuses these checkpoints.
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


TEMPORAL_MODELS = False  # module default for pipelines built without loading checkpoints (tests)

# Smallest CME (pixels in the larger 512x512 panel mask) for which a 3D GCS fit is attempted.
MIN_GCS_EVIDENCE_PX = 2000
# A GCS shell overlapping the detected CME this poorly does not describe it (two CMEs in one
# mask, a mask shape no single shell reproduces, or near-coincident STEREO/LASCO views). The fit
# and its hazard are still reported but flagged, and the GUI draws the shell dashed.
GCS_LOW_CONFIDENCE_IOU = 0.35
STEREO_LASCO_MAX_AREA_RATIO = 2.0
# ... and a STEREO mask below this fraction of the LASCO mask is not used for the fit either
# (2026-10-07). Human-labelled frames go below 0.10 in 5/336 (median 0.27); in the ops real-world
# test, 300-800 px STEREO specks next to 3-10k px LASCO CMEs pulled single-shell fits to mean IoU
# 0.14-0.24 (GUI FAIL), while the LASCO-only fit reached LASCO IoU 0.38-0.50.
STEREO_LASCO_MIN_AREA_RATIO = 0.12


# Rule 7 dual-opinion escalation: probability floors of each expert's raw LASCO opinion.
LIMB_OPINION_FLOOR = 0.35
HALO_OPINION_FLOOR = float(os.environ.get("CME_HALO_OPINION_FLOOR", "0.35"))


# Raw-trigger speck filter: isolated components below this size (cosmic-ray hits, stars,
# running-difference noise during particle storms) are removed from the raw LASCO trigger mask.
# This is component removal, not erosion, so connected faint shock fronts are untouched (Rule 7).
RAW_TRIGGER_MIN_ISLAND = 50

# STEREO COR2 panel post-processing (Limb / Halo expert). The panel is ~17 px/Rs against ~40 px/Rs
# for LASCO, so the same CME covers ~5x fewer pixels there.
STEREO_OPEN_KERNEL_LIMB = 3
STEREO_MIN_ISLAND_LIMB = 150
STEREO_MIN_ISLAND_HALO = 200


HALO_TRIGGER_MIN_FILL = 0.5


def drop_trigger_specks(mask, min_size=None):
    min_size = RAW_TRIGGER_MIN_ISLAND if min_size is None else min_size
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            keep[labels == i] = 1
    return keep


def evaluate_raw_halo_trigger(mask):
    y, x = np.where(mask == 1)
    if len(y) == 0:
        return False, 0, 0, 0
    dx = x - 256.0
    dy = 256.0 - y
    angles = (np.degrees(np.arctan2(-dx, dy)) + 360.0) % 360.0
    q1 = np.sum((angles >= 0) & (angles < 90)) > 0
    q2 = np.sum((angles >= 90) & (angles < 180)) > 0
    q3 = np.sum((angles >= 180) & (angles < 270)) > 0
    q4 = np.sum((angles >= 270) & (angles < 360)) > 0
    quads = int(q1) + int(q2) + int(q3) + int(q4)
    active = len(np.unique(angles.astype(int)))
    # AW = 360 - longest circular run of empty 1-degree bins. (The previous loop measured the
    # spacing between consecutive empty bins, i.e. the longest OCCUPIED run, so a 40-degree CME
    # read as AW ~320 and falsely escalated narrow CMEs to Halo.)
    hist, _ = np.histogram(angles, bins=360, range=(0, 360))
    empty = np.concatenate([hist, hist]) == 0
    max_gap = run = 0
    for e in empty:
        run = run + 1 if e else 0
        max_gap = max(max_gap, run)
    aw = 360 - min(max_gap, 360)

    # Rule 7: Only SOHO LASCO C2 has authority to auto-trigger Full Halo mode.
    # Fill rule (owner decision 2026-10-07): the AW path needs the occupied 1-degree bins to cover at
    # least HALO_TRIGGER_MIN_FILL of the AW, and touching 4 quadrants alone no longer triggers.
    # False triggers were a few fragments far apart (AW 191-245 from 54-96 occupied bins); real halos
    # fill ~80% (e.g. 168 of 203). scripts/eval/halo_trigger_variants.py, 251 labelled frames: CDAW
    # halos 9/25 -> 9/25, non-halo CMEs < 200 deg 8/129 -> 4/129, CDAW-wide non-halo 4/20 -> 3/20, quiet 0/77.
    is_halo = quads >= 3 and ((aw >= 200 and active >= HALO_TRIGGER_MIN_FILL * aw) or active >= 200)
    # The former Rule 1 band (AW 90-260 never triggers) was dropped by owner decision 2026-10-05:
    # with it only 2/25 CDAW halos reached Halo mode (their C2 masks are 130-240 deg wide); without
    # it 9/25, with 5/115 non-halo CMEs escalated (3 of them CDAW partial halos >= 134 deg) and
    # 0/50 quiet frames (scripts/eval measurement on clear + unseen CDAW sets).
    return is_halo, aw, active, quads


def postprocess_cme_probs(prob_cme, raw_pred, use_halo_expert=False, thresholds=None,
                          img_size=(1024, 512), image_path=""):
    w = img_size[0]
    h = img_size[1]
    mid_x = w // 2

    if thresholds is None:
        thresholds = HALO_THRESHOLDS if use_halo_expert else LIMB_THRESHOLDS
    thr_stereo, thr_lasco = thresholds['stereo'], thresholds['lasco']
    th_map = np.zeros((h, w), dtype=np.float32)
    th_map[:, :mid_x] = thr_stereo   # Rule 10: STEREO left, LASCO right
    th_map[:, mid_x:] = thr_lasco

    cme_candidate = (prob_cme >= th_map).astype(np.uint8)

    # Occulter suppression (Rule 8): STEREO r <= 25 px, LASCO r <= 44 px
    r_left, r_right = 25.0, 44.0

    Y_g, X_g = np.ogrid[:h, :w]
    occ_l = ((X_g - 256.0)**2 + (Y_g - 256.0)**2) <= (r_left**2)
    occ_r = ((X_g - 768.0)**2 + (Y_g - 256.0)**2) <= (r_right**2)
    cme_candidate[occ_l | occ_r] = 0

    cme_candidate_raw = cme_candidate.copy()

    kernel_size = 3 if use_halo_expert else 7
    kernel_stereo = 3 if use_halo_expert else STEREO_OPEN_KERNEL_LIMB
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    morph_kernel_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_stereo, kernel_stereo))
    cme_candidate[:, :mid_x] = cv2.morphologyEx(cme_candidate[:, :mid_x].copy(), cv2.MORPH_OPEN, morph_kernel_s)
    cme_candidate[:, mid_x:] = cv2.morphologyEx(cme_candidate[:, mid_x:].copy(), cv2.MORPH_OPEN, morph_kernel)

    # Island noise filtering: 150 px for Limb Expert, 80 px for Halo Expert (retaining faint shock fragments)
    min_island_lasco = 80 if use_halo_expert else 150
    min_island_stereo = STEREO_MIN_ISLAND_HALO if use_halo_expert else STEREO_MIN_ISLAND_LIMB

    min_island_l, min_island_r = min_island_stereo, min_island_lasco

    def _filter_panel_components(panel_bin, min_island, max_streamer_ar=6.0, max_streamer_area=3000):
        n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(panel_bin, connectivity=8)
        cleaned = panel_bin.copy()
        for lbl in range(1, n_cc):
            area = stats[lbl, cv2.CC_STAT_AREA]
            if area < min_island:
                cleaned[lab == lbl] = 0
                continue
            # Streamer suppression: Discard needle-like radial rays/streamers (L/W > 6.0)
            if area < max_streamer_area:
                bw = max(stats[lbl, cv2.CC_STAT_WIDTH], 1)
                bh = max(stats[lbl, cv2.CC_STAT_HEIGHT], 1)
                ar = max(bw / bh, bh / bw)
                if ar > max_streamer_ar:
                    cleaned[lab == lbl] = 0
        return cleaned

    left_c = _filter_panel_components(cme_candidate[:, :mid_x].copy(), min_island_l)
    right_c = _filter_panel_components(cme_candidate[:, mid_x:].copy(), min_island_r)

    clean_cme = np.hstack([left_c, right_c])

    default_class = np.zeros((h, w), dtype=np.uint8)
    default_class[:, :mid_x] = 2   # STEREO CME
    default_class[:, mid_x:] = 1   # LASCO CME

    final_mask = np.where(clean_cme > 0, np.where(raw_pred > 0, raw_pred, default_class), 0).astype(np.uint8)

    return final_mask, cme_candidate_raw


class CMEAutomationPipeline:
    def __init__(self, model_path=MODEL_LIMB_PATH, model_halo_path=MODEL_HALO_PATH, device=None, enable_gcs=True, stereo_lon=65.0, lasco_lon=0.0):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        print(f"Loading Dual-Expert CME Segmentation Models on {self.device}...")

        self.model_limb = UNetCMESegmenter(num_classes=3).to(self.device)
        self.model_halo = UNetCMESegmenter(num_classes=3).to(self.device)

        ckpt_limb = None
        if os.path.exists(model_path):
            ckpt_limb = _load_checkpoint(model_path, self.device)
            self.model_limb.load_state_dict(ckpt_limb['model_state_dict'])
            print(f" -> [Limb Expert] Loaded {model_path} (Val CME Dice: {ckpt_limb.get('best_cme_dice', 0.0):.4f})")
        else:
            print(f"WARNING: Limb Expert path {model_path} not found!")

        ckpt_halo = None
        if os.path.exists(model_halo_path):
            ckpt_halo = _load_checkpoint(model_halo_path, self.device)
            self.model_halo.load_state_dict(ckpt_halo['model_state_dict'])
            print(f" -> [Halo Expert] Loaded {model_halo_path} (Val CME Dice: {ckpt_halo.get('best_cme_dice', 0.0):.4f})")
        else:
            print(f"WARNING: Halo Expert path {model_halo_path} not found! Falling back to Limb Expert.")
            self.model_halo = self.model_limb

        self.model_stereo = None
        if MODEL_STEREO_PATH and os.path.exists(MODEL_STEREO_PATH):
            ckpt_stereo = _load_checkpoint(MODEL_STEREO_PATH, self.device)
            self.model_stereo = UNetCMESegmenter(num_classes=3).to(self.device)
            self.model_stereo.load_state_dict(ckpt_stereo['model_state_dict'])
            self.model_stereo.eval()
            if ckpt_limb is not None and checkpoint_input_format(ckpt_stereo, MODEL_STEREO_PATH) != checkpoint_input_format(ckpt_limb, model_path):
                raise ValueError("STEREO-panel model and Limb Expert expect different input formats")
            print(f" -> [STEREO panel] Loaded {MODEL_STEREO_PATH} (Limb Expert, left panel only)")

        fmt_limb = checkpoint_input_format(ckpt_limb, model_path) if ckpt_limb is not None else None
        fmt_halo = checkpoint_input_format(ckpt_halo, model_halo_path) if ckpt_halo is not None else fmt_limb
        if fmt_limb != fmt_halo:
            raise ValueError(f"Limb ({fmt_limb}) and Halo ({fmt_halo}) experts expect different input formats")
        self.temporal_input = fmt_limb == 'temporal_v1'
        print(f" -> Model input format: {fmt_limb}")

        self.model_limb.eval()
        self.model_halo.eval()
        
        self.enable_gcs = enable_gcs
        if self.enable_gcs:
            self.gcs_engine = GCSAutomation(stereo_lon=stereo_lon, lasco_lon=lasco_lon)
            print("Automated 3D GCS (Graduated Cylindrical Shell) Modeling Enabled.")
        else:
            self.gcs_engine = None

        os.makedirs(OUTPUT_DIR, exist_ok=True)

    def predict_mask(self, image_path, img_size=(1024, 512), use_halo_expert=False,
                     return_raw=False, return_probs=False):
        if getattr(self, 'temporal_input', TEMPORAL_MODELS):
            image_path = temporal_input.resolve_model_input(image_path)
        orig_img = Image.open(image_path).convert('RGB')
        
        if orig_img.size != img_size:
            orig_img = orig_img.resize(img_size, Image.BILINEAR)
            
        img_np = np.array(orig_img)
        img_norm = img_np.astype(np.float32) / 255.0
        img_tensor = torch.tensor(img_norm).permute(2, 0, 1).unsqueeze(0).to(self.device)

        active_model = self.model_halo if use_halo_expert else self.model_limb
        with torch.no_grad():
            outputs = active_model(img_tensor)
            probs = torch.softmax(outputs, dim=1).squeeze(0)
            if use_halo_expert and HALO_TTA:
                flipped = torch.softmax(active_model(torch.flip(img_tensor, dims=[2])), dim=1).squeeze(0)
                probs = 0.5 * (probs + torch.flip(flipped, dims=[1]))
            if not use_halo_expert and self.model_stereo is not None:
                half = probs.shape[2] // 2
                probs[:, :, :half] = torch.softmax(self.model_stereo(img_tensor), dim=1).squeeze(0)[:, :, :half]
            prob_cme = (probs[1] + probs[2]).cpu().numpy()
            raw_pred = torch.argmax(probs, dim=0).cpu().numpy().astype(np.uint8)

        final_mask, cme_candidate_raw = postprocess_cme_probs(
            prob_cme, raw_pred, use_halo_expert=use_halo_expert,
            img_size=img_size, image_path=image_path)

        if return_raw and return_probs:
            return img_np, final_mask, cme_candidate_raw, prob_cme
        if return_raw:
            return img_np, final_mask, cme_candidate_raw
        if return_probs:
            return img_np, final_mask, prob_cme
        return img_np, final_mask

    def _compose_visuals(self, orig_img, pred_mask, gcs_res, r_sun_stereo, r_sun_lasco):
        h, w = orig_img.shape[:2]
        mid_x = w // 2
        overlay_img = orig_img.copy()
        cme_u8 = np.isin(pred_mask, [1, 2]).astype(np.uint8)
        left_cx, right_cx = mid_x // 2, mid_x + mid_x // 2
        cy = h // 2
        left_r = int(21 * h / 512.0) if r_sun_stereo < 25.0 else int(40 * h / 512.0)
        right_r = int(40 * h / 512.0)
        # OpenCV 4.13 rejects bool arrays in cv2.circle
        cv2.circle(cme_u8, (left_cx, cy), left_r, 0, -1)
        cv2.circle(cme_u8, (right_cx, cy), right_r, 0, -1)
        cme_indices = cme_u8.astype(bool)
        overlay_img[cme_indices] = (
            overlay_img[cme_indices] * 0.4 + np.array([255, 50, 50]) * 0.6
        ).astype(np.uint8)

        gcs_overlay_img = orig_img.copy()
        if self.enable_gcs and gcs_res and gcs_res.get('height', 0) > 1.5:
            left_sq = cv2.resize(orig_img[:, :mid_x], (h, h), interpolation=cv2.INTER_LINEAR)
            right_sq = cv2.resize(orig_img[:, mid_x:], (h, h), interpolation=cv2.INTER_LINEAR)
            gcs_renderer = GCSModel(
                lon=gcs_res['lon'], lat=gcs_res['lat'], tilt=gcs_res['tilt'],
                half_angle=gcs_res['half_angle'], aspect_ratio=gcs_res['aspect_ratio'],
                height=gcs_res['height']
            )
            center_sq = (h // 2, h // 2)
            left_rendered_sq = gcs_renderer.render_wireframe_on_image(
                left_sq, obs_lon=self.gcs_engine.stereo_lon, center=center_sq,
                r_sun_pixels=r_sun_stereo, color=(0, 255, 0), thickness=2
            )
            right_rendered_sq = gcs_renderer.render_wireframe_on_image(
                right_sq, obs_lon=self.gcs_engine.lasco_lon, center=center_sq,
                r_sun_pixels=r_sun_lasco, color=(0, 255, 255), thickness=2
            )
            gcs_overlay_img[:, :mid_x] = cv2.resize(left_rendered_sq, (mid_x, h))
            gcs_overlay_img[:, mid_x:] = cv2.resize(right_rendered_sq, (mid_x, h))
        return overlay_img, gcs_overlay_img

    def process_image(self, image_path, save_overlay=True, force_halo=False, return_visuals=False,
                      allow_halo=True):
        source_path = image_path
        if getattr(self, 'temporal_input', TEMPORAL_MODELS):
            # Production models take running-difference composites of Helioviewer native frames;
            # screenshots are rebuilt from their timestamp (raises if that is impossible).
            image_path = temporal_input.resolve_model_input(image_path)
        filename = os.path.basename(image_path)
        timestamp = extract_timestamp_from_filename(filename)
        r_sun_stereo, r_sun_lasco, _, _ = get_instrument_scales(filename)

        use_halo = force_halo
        orig_img, pred_mask, raw_mask, prob_cme = self.predict_mask(
            image_path,
            use_halo_expert=use_halo,
            return_raw=True,
            return_probs=True,
        )
        
        h, w = pred_mask.shape
        mid_x = w // 2
        
        # --- Pre-Escalation Check using RAW mask (before 7x7 erosion destroys faint shock fronts) ---
        # Generate a high-sensitivity raw mask specifically for halo triggering (min allowed by Rule 9 is 0.35)
        raw_halo_trigger_mask = (prob_cme >= LIMB_OPINION_FLOOR).astype(np.uint8)
        m_s_raw_check = np.isin(raw_halo_trigger_mask[:, :mid_x], [1, 2]).astype(np.uint8)
        m_l_raw_check = np.isin(raw_halo_trigger_mask[:, mid_x:], [1, 2]).astype(np.uint8)

        m_l_raw_check = cv2.resize(m_l_raw_check, (512, 512), interpolation=cv2.INTER_NEAREST) if m_l_raw_check.shape[1] != 512 else m_l_raw_check.copy()
        m_s_raw_check = cv2.resize(m_s_raw_check, (512, 512), interpolation=cv2.INTER_NEAREST) if m_s_raw_check.shape[1] != 512 else m_s_raw_check.copy()
        cv2.circle(m_s_raw_check, (256, 256), 25 if r_sun_stereo < 25.0 else 44, 0, -1)
        cv2.circle(m_l_raw_check, (256, 256), 44, 0, -1)
        m_l_raw_check = drop_trigger_specks(m_l_raw_check)
        
        is_auto_halo, raw_aw, active_bins, raw_quads = evaluate_raw_halo_trigger(m_l_raw_check)
        raw_aw_halo = 0
        if not allow_halo:
            is_auto_halo = False
        elif not use_halo:
            _, _, _, prob_cme_halo = self.predict_mask(
                image_path, use_halo_expert=True, return_raw=True, return_probs=True,
            )
            raw_halo_trigger_mask_h = (prob_cme_halo >= HALO_OPINION_FLOOR).astype(np.uint8)
            m_l_raw_check_h = np.isin(raw_halo_trigger_mask_h[:, mid_x:], [1, 2]).astype(np.uint8)
            m_l_raw_check_h = cv2.resize(m_l_raw_check_h, (512, 512), interpolation=cv2.INTER_NEAREST) if m_l_raw_check_h.shape[1] != 512 else m_l_raw_check_h.copy()
            cv2.circle(m_l_raw_check_h, (256, 256), 44, 0, -1)
            m_l_raw_check_h = drop_trigger_specks(m_l_raw_check_h)
            is_auto_halo_h, raw_aw_halo, _, _ = evaluate_raw_halo_trigger(m_l_raw_check_h)
            is_auto_halo = is_auto_halo or is_auto_halo_h

        m_s_raw = np.isin(pred_mask[:, :mid_x], [1, 2]).astype(np.uint8)
        m_l_raw = np.isin(pred_mask[:, mid_x:], [1, 2]).astype(np.uint8)

        m_s = cv2.resize(m_s_raw, (512, 512), interpolation=cv2.INTER_NEAREST) if m_s_raw.shape[1] != 512 else m_s_raw.copy()
        m_l = cv2.resize(m_l_raw, (512, 512), interpolation=cv2.INTER_NEAREST) if m_l_raw.shape[1] != 512 else m_l_raw.copy()

        # Suppress inner occulter disk on 512x512 panels to prevent central noise from distorting fit
        cv2.circle(m_s, (256, 256), 25 if r_sun_stereo < 25.0 else 44, 0, -1)
        cv2.circle(m_l, (256, 256), 44, 0, -1)

        # 1. Morphological filtering (Streamer & Star Spike Suppression)
        m_s = filter_small_components(m_s, min_size=100)
        m_l = filter_small_components(m_l, min_size=100)

        # 2. Epipolar Mask Disambiguation (Rule 20)
        # We MUST disambiguate BEFORE calculating angular_width, otherwise a false streamer 
        # on the opposite limb will artificially inflate AW and trigger a false Halo escalation!
        stereo_lon_current, stereo_lat_current = get_stereo_ephemeris(timestamp)
        m_s, m_l = disambiguate_masks_via_epipolar_geometry(m_s, m_l, r_sun_stereo, r_sun_lasco, stereo_lon_current, stereo_lat_current)

        params = compute_cme_parameters(m_l, center=(256.0, 256.0), r_sun_pixels=r_sun_lasco)
        p_stereo = compute_cme_parameters(m_s, center=(256.0, 256.0), r_sun_pixels=r_sun_stereo)

        # Stage 2: Dual-Expert Automatic Escalation
        if not use_halo and is_auto_halo:
            print(f"[{timestamp}] Auto-Escalating to Halo Expert (LASCO raw AW: limb-opinion={raw_aw:.1f}, halo-opinion={raw_aw_halo:.1f})")
            orig_img, pred_mask = self.predict_mask(image_path, use_halo_expert=True, return_raw=False)
            # Persist the routing decision so telemetry and the downstream GCS
            # fitter use the same expert that produced the active mask.
            use_halo = True
            m_s_raw = np.isin(pred_mask[:, :mid_x], [1, 2]).astype(np.uint8)
            m_l_raw = np.isin(pred_mask[:, mid_x:], [1, 2]).astype(np.uint8)
            m_s = cv2.resize(m_s_raw, (512, 512), interpolation=cv2.INTER_NEAREST) if m_s_raw.shape[1] != 512 else m_s_raw.copy()
            m_l = cv2.resize(m_l_raw, (512, 512), interpolation=cv2.INTER_NEAREST) if m_l_raw.shape[1] != 512 else m_l_raw.copy()
            cv2.circle(m_s, (256, 256), 25 if r_sun_stereo < 25.0 else 44, 0, -1)
            cv2.circle(m_l, (256, 256), 44, 0, -1)
            
            m_s = filter_small_components(m_s, min_size=100)
            m_l = filter_small_components(m_l, min_size=100)
            m_s, m_l = disambiguate_masks_via_epipolar_geometry(m_s, m_l, r_sun_stereo, r_sun_lasco, stereo_lon_current, stereo_lat_current)
            
            params = compute_cme_parameters(m_l, center=(256.0, 256.0), r_sun_pixels=r_sun_lasco)
            p_stereo = compute_cme_parameters(m_s, center=(256.0, 256.0), r_sun_pixels=r_sun_stereo)

        # STEREO can supply 2D telemetry when LASCO is empty, but only LASCO
        # morphology (or explicit force_halo) has authority to label a Full Halo.
        if params['cme_pixel_count'] == 0:
            params = p_stereo.copy()
            params['is_halo'] = bool(use_halo)
            params['is_full_halo'] = bool(use_halo)

        params['filename'] = filename
        params['source_path'] = source_path
        params['model_input_path'] = image_path
        params['timestamp'] = timestamp
        params['timestamp_str'] = timestamp.strftime('%Y-%m-%d %H:%M:%S') if timestamp else "N/A"
        params['active_expert'] = (f"Halo Expert ({os.path.splitext(os.path.basename(MODEL_HALO_PATH))[0]})"
                                  if use_halo else "Limb Expert (cme_unet_best)")

        gcs_res = None
        hazard = None
        if self.enable_gcs:
            # Minimum-evidence gate: fitting a 3D shell to a few hundred stray pixels (noise,
            # streamer tips, a CME not yet in the field) produced arbitrary wireframes and hazards.
            # Only 1 of 343 non-empty ground-truth frames has a largest panel CME below this size.
            if max(int((m_s > 0).sum()), int((m_l > 0).sum())) < MIN_GCS_EVIDENCE_PX:
                m_s = np.zeros_like(m_s)
                m_l = np.zeros_like(m_l)
            # A STEREO mask far larger than the LASCO one pulls the dual-view fit off the LASCO CME
            # (2011-09-24: LASCO IoU 0.10 dual vs 0.42 LASCO-only). Human-labelled frames never exceed
            # a STEREO/LASCO area ratio of 1.40 (339 frames, p99 1.22); beyond the cap LASCO, the
            # Rule 7 authority, is fitted alone and STEREO is reported as unconstrained.
            stereo_ignored = bool((m_l > 0).sum() > 0 and
                                  ((m_s > 0).sum() > STEREO_LASCO_MAX_AREA_RATIO * (m_l > 0).sum() or
                                   0 < (m_s > 0).sum() < STEREO_LASCO_MIN_AREA_RATIO * (m_l > 0).sum()))
            if stereo_ignored:
                m_s = np.zeros_like(m_s)
            params['gcs_stereo_ignored'] = stereo_ignored
            gcs_res = self.gcs_engine.fit(
                m_s, m_l,
                r_sun_stereo=r_sun_stereo, r_sun_lasco=r_sun_lasco,
                max_iter=30, obs_time=timestamp, force_halo=use_halo
            )
            hazard = self.gcs_engine.assess_earth_hazard(gcs_res)

            params['gcs_lon'] = gcs_res['lon']
            params['gcs_lat'] = gcs_res['lat']
            params['gcs_tilt'] = gcs_res['tilt']
            params['gcs_half_angle'] = gcs_res['half_angle']
            params['gcs_aspect_ratio'] = gcs_res['aspect_ratio']
            params['gcs_height'] = gcs_res['height']
            params['height'] = gcs_res['height']
            params['gcs_mean_iou'] = gcs_res['mean_iou']
            params['gcs_earth_directed'] = hazard['is_earth_directed']
            params['gcs_hazard_level'] = hazard['hazard_level']
            params['gcs_earth_separation_deg'] = hazard['earth_separation_deg']
            params['gcs_is_halo_mode'] = gcs_res.get('is_halo_mode', False) or use_halo
            params['gcs_low_confidence'] = bool(gcs_res['height'] > 0 and gcs_res['mean_iou'] < GCS_LOW_CONFIDENCE_IOU)
            # One-view fit: with no CME segmented in one coronagraph, the longitude cannot be told
            # from its plane-of-sky mirror (LASCO alone: L vs 180-L), so the shell drawn in that
            # panel is a guess (2011-12-27: CME on the STEREO east side, shell drawn on the west).
            has_s, has_l = bool((m_s > 0).any()), bool((m_l > 0).any())
            params['gcs_unconstrained_view'] = ('STEREO' if has_l and not has_s else
                                                'LASCO' if has_s and not has_l else None)

        # Keep every segmented CME for event tracking. The single-shell fit uses
        # selected components and may deliberately ignore a view; expose those
        # exact masks separately so GUI contours describe the fitted evidence.
        gcs_mask = np.zeros_like(pred_mask)
        for panel_index, panel_mask in enumerate((m_s, m_l)):
            start, stop = panel_index * mid_x, (panel_index + 1) * mid_x
            retained = cv2.resize(panel_mask, (stop - start, h), interpolation=cv2.INTER_NEAREST) > 0
            gcs_mask[:, start:stop][retained] = 2 if panel_index == 0 else 1

        overlay_img = gcs_overlay_img = None
        if save_overlay or return_visuals:
            overlay_img, gcs_overlay_img = self._compose_visuals(
                orig_img, pred_mask, gcs_res, r_sun_stereo, r_sun_lasco
            )

        if save_overlay:
            h, w = orig_img.shape[:2]
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            short_name = filename[:38] + "..." if len(filename) > 38 else filename
            axes[0, 0].imshow(orig_img)
            axes[0, 0].set_title(f"Original Dual-View Coronagraph ({short_name})", fontsize=11, fontweight='bold', pad=8)
            axes[0, 0].axis('off')

            axes[0, 1].imshow(pred_mask, cmap='viridis')
            axes[0, 1].set_title("U-Net Predicted Mask (0:BG, 1:LASCO CME, 2:STEREO CME)", fontsize=11, fontweight='bold', pad=8)
            axes[0, 1].axis('off')

            axes[1, 0].imshow(overlay_img)
            title_2d = f"2D Detection: PA {params['central_pa']}° | Width: {params['angular_width']}° | R: {params['leading_edge_r']} R☉"
            axes[1, 0].set_title(title_2d, fontsize=11, fontweight='bold', color='darkred', pad=8)
            axes[1, 0].axis('off')

            axes[1, 1].imshow(gcs_overlay_img)
            if self.enable_gcs and gcs_res:
                title_3d = (f"3D GCS Fit: Lon={gcs_res['lon']}°, Lat={gcs_res['lat']}°, Height={gcs_res['height']} R☉\n"
                            f"Earth Hazard: {hazard['hazard_level']} (Sep: {hazard['earth_separation_deg']}° | Mean IoU: {gcs_res['mean_iou']})")
            else:
                title_3d = "3D GCS Wireframe Overlay"
            axes[1, 1].set_title(title_3d, fontsize=11, fontweight='bold', color='navy', pad=8)
            axes[1, 1].axis('off')

            plt.tight_layout()
            save_name = f"result_{os.path.splitext(filename)[0]}.png"
            plt.savefig(os.path.join(OUTPUT_DIR, save_name), dpi=150)
            plt.close()

        if return_visuals:
            return {
                'params': params,
                'original': orig_img,
                'mask': pred_mask,
                'gcs_mask': gcs_mask,
                'unet_overlay': overlay_img,
                'gcs_overlay': gcs_overlay_img,
            }
        return params

    def process_sequence(self, image_paths):
        results = []
        for img_path in sorted(image_paths):
            p = self.process_image(img_path, save_overlay=True)
            results.append(p)

        velocity_2d_kms = calculate_cme_velocity(results)
        
        velocity_3d_kms = 0.0
        if self.enable_gcs:
            velocity_3d_kms = self.gcs_engine.calculate_3d_velocity(results)
        
        catalog_rows = []
        for r in results:
            arrival_hours = None
            if self.enable_gcs and r.get('gcs_earth_directed', False) and velocity_3d_kms > 0:
                arrival_hours = self.gcs_engine.estimate_arrival_time_hours(velocity_3d_kms, r.get('gcs_height', 0))

            row = {
                'Filename': r['filename'],
                'Time (UTC)': r['timestamp_str'],
                'Central PA (deg)': r['central_pa'],
                'Angular Width (deg)': r['angular_width'],
                'Leading Edge (R_sun)': r['leading_edge_r'],
                'Velocity 2D (km/s)': velocity_2d_kms if r['cme_pixel_count'] > 0 else 0.0,
                'Is Halo': r['is_halo']
            }

            if self.enable_gcs:
                row.update({
                    'GCS Longitude (deg)': r.get('gcs_lon', 0.0),
                    'GCS Latitude (deg)': r.get('gcs_lat', 0.0),
                    'GCS Tilt (deg)': r.get('gcs_tilt', 0.0),
                    'GCS Half Angle (deg)': r.get('gcs_half_angle', 0.0),
                    'GCS Aspect Ratio': r.get('gcs_aspect_ratio', 0.0),
                    'GCS 3D Height (R_sun)': r.get('gcs_height', 0.0),
                    'GCS 3D Velocity (km/s)': velocity_3d_kms if r['cme_pixel_count'] > 0 else 0.0,
                    'GCS Mean IoU': r.get('gcs_mean_iou', 0.0),
                    'Earth Directed': r.get('gcs_earth_directed', False),
                    'Hazard Level': r.get('gcs_hazard_level', 'N/A'),
                    'Estimated Transit (hours)': arrival_hours if arrival_hours else 'N/A'
                })
            catalog_rows.append(row)

        df = pd.DataFrame(catalog_rows)
        csv_save_path = os.path.join(OUTPUT_DIR, "cme_catalog_output.csv")
        df.to_csv(csv_save_path, index=False)
        print(f"\nSuccessfully processed {len(results)} frames.")
        print(f"Calculated 2D Plane-of-Sky Velocity: {velocity_2d_kms} km/s")
        if self.enable_gcs:
            print(f"Calculated True De-Projected 3D GCS Velocity: {velocity_3d_kms} km/s")
        print(f"Catalog exported to {csv_save_path}")

        return df

if __name__ == "__main__":
    pipeline = CMEAutomationPipeline(enable_gcs=True)
    test_images = sorted(glob.glob(os.path.join(ROOT, "data/test/*.jpg")))
    if test_images:
        print(f"Running automated 3D GCS pipeline test on {min(5, len(test_images))} test set images...")
        catalog_df = pipeline.process_sequence(test_images[:5])
        print("\n--- Space Weather 3D GCS Catalog Summary Preview ---")
        cols_to_show = [c for c in ['Time (UTC)', 'Central PA (deg)', 'GCS Longitude (deg)', 
                                   'GCS Latitude (deg)', 'GCS 3D Height (R_sun)', 'GCS 3D Velocity (km/s)', 
                                   'Earth Directed', 'Hazard Level'] if c in catalog_df.columns]
        print(catalog_df[cols_to_show].to_string())
    else:
        print("No test images found. Please run dataset_prep.py first.")
