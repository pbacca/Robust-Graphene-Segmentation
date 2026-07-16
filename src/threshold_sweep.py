"""
threshold_sweep.py

O(N) Post-processing Calibration Pipeline.
Instead of engaging in computationally expensive full-model retraining to correct 
aleatoric observation bias, this script sweeps decision thresholds and morphological 
filters across cached out-of-fold probability maps. 

Objective: Neutralize systemic false-positive area floors while maintaining 
strict boundary-excluded Dice coefficients.
"""
import os
import numpy as np
import torch
import cv2
import segmentation_models_pytorch as smp
from sklearn.model_selection import KFold
from scipy.stats import linregress

import graphene_data as gd
from pytorch_unet_cv import (BEFORE_DIR, AFTER_DIR, MASK_DIR, OUT_DIR,
                             N_FOLDS, SEED, DEVICE)


def load_model(fold):
    m = smp.Unet("resnet18", encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(OUT_DIR, f"best_fold{fold}.pt"),
                                 map_location=DEVICE))
    m.eval()
    return m


def remove_small(binary, min_size):
    """Applies morphological filtering to prune micro-artifacts."""
    if min_size <= 0:
        return binary
    b = binary.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(b)
    out = np.zeros_like(b)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            out[lab == i] = 1
    return out.astype(np.float32)


@torch.no_grad()
def collect_probs():
    """Aggregates raw probability tensors across all CV folds."""
    manifest = gd.build_manifest(BEFORE_DIR, AFTER_DIR, MASK_DIR, verbose=False)
    prepared, kept = [], []
    for t in manifest:
        s = gd.prepare_sample(t, size=1024, add_fibre_to_ignore=True)
        if s is not None:
            prepared.append(s); kept.append(t)
            
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    probs, gts, valids = [], [], []
    
    for fold, (_, va) in enumerate(kf.split(prepared)):
        model = load_model(fold)
        for i in va:
            s = prepared[i]
            x = torch.from_numpy(s['img'].transpose(2, 0, 1))[None].float().to(DEVICE)
            probs.append(torch.sigmoid(model(x))[0, 0].cpu().numpy())
            gts.append(s['mask'])
            valids.append(1.0 - s['ignore'])
            
    return probs, gts, valids


def evaluate_operating_point(probs, gts, valids, thr, min_size):
    """Evaluates systemic area bias and topological precision at a given threshold."""
    dice_full, dice_valid, signed, gt_all, pr_all = [], [], [], [], []
    
    for prob, gt, valid in zip(probs, gts, valids):
        pred = (prob > thr).astype(np.float32)
        pred = remove_small(pred, min_size)
        
        dice_full.append(gd.dice_np(pred, gt))
        dice_valid.append(gd.dice_np(pred * valid, gt * valid))
        
        ga, pa = float((gt > .5).sum()), float((pred > .5).sum())
        signed.append((pa - ga) / (ga + 1e-6) * 100)
        gt_all.append(ga); pr_all.append(pa)
        
    lr = linregress(gt_all, pr_all)
    micro = np.sum(np.abs(np.array(pr_all) - np.array(gt_all))) / np.sum(gt_all) * 100
    
    return (np.mean(dice_full), np.mean(dice_valid), np.mean(signed),
            micro, lr.rvalue**2, lr.intercept)


def main():
    probs, gts, valids = collect_probs()
    print(f"Collected out-of-fold probabilities for {len(probs)} images\n")
    print(f"{'Thr':>5}{'MinSz':>7}{'DiceFull':>10}{'DiceValid':>11}"
          f"{'Signed%':>9}{'Micro%':>8}{'R2':>7}{'Intercept':>11}")
          
    best = None
    for min_size in (0, 150, 400):
        for thr in np.arange(0.30, 0.91, 0.05):
            df, dv, sg, mi, r2, inter = evaluate_operating_point(
                probs, gts, valids, thr, min_size)
            print(f"{thr:5.2f}{min_size:7d}{df:10.3f}{dv:11.3f}"
                  f"{sg:+9.1f}{mi:8.1f}{r2:7.3f}{inter:11.0f}")
                  
            # Strategy: Minimize area bias while maintaining valid Dice >= 0.78
            if dv >= 0.78:
                score = abs(sg)
                if best is None or score < best[0]:
                    best = (score, thr, min_size, df, dv, sg, mi, r2)
        print()
        
    if best:
        _, thr, ms, df, dv, sg, mi, r2 = best
        print("------------------------------------------------------------")
        print(f"OPTIMAL OPERATING POINT: Threshold = {thr:.2f}, Min Size = {ms}")
        print(f"  DiceFull {df:.3f} | DiceValid {dv:.3f} | Signed Error {sg:+.1f}% | "
              f"Micro Error {mi:.1f}% | R2 {r2:.3f}")
        print("  (Selected via minimum absolute area bias subject to Boundary-Excluded Dice >= 0.78)")


if __name__ == "__main__":
    main()