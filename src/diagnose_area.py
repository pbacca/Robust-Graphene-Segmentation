"""
diagnose_area.py  --  Diagnostic utility for area estimation bias.

Generates out-of-fold predictions to evaluate systemic prediction bias vs. 
ground truth. Outputs coverage statistics, false-positive analysis on 
background fibers, and generates Bland-Altman and correlation plots.
"""
import os
import numpy as np
import torch
import segmentation_models_pytorch as smp
from sklearn.model_selection import KFold
from scipy.stats import linregress
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

import graphene_data as gd
from pytorch_unet_cv import (BEFORE_DIR, AFTER_DIR, MASK_DIR, OUT_DIR,
                             N_FOLDS, SEED, DEVICE)


def load_model(fold):
    """Loads the optimal weights for a specific CV fold."""
    m = smp.Unet("resnet18", encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(OUT_DIR, f"best_fold{fold}.pt"),
                                 map_location=DEVICE))
    m.eval()
    return m


@torch.no_grad()
def predict(model, sample):
    """Executes prediction on the compute device."""
    x = torch.from_numpy(sample['img'].transpose(2, 0, 1))[None].float().to(DEVICE)
    prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
    return (prob > 0.5).astype(np.float32)


def main():
    manifest = gd.build_manifest(BEFORE_DIR, AFTER_DIR, MASK_DIR, verbose=False)
    prepared, kept = [], []
    for t in manifest:
        s = gd.prepare_sample(t, size=1024, add_fibre_to_ignore=True)
        if s is not None:
            prepared.append(s); kept.append(t)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows = []
    
    # Process out-of-fold predictions
    for fold, (_, va) in enumerate(kf.split(prepared)):
        model = load_model(fold)
        for i in va:
            s, t = prepared[i], kept[i]
            pred = predict(model, s)
            gt = s['mask']
            
            # Generate fiber mask to evaluate over-segmentation robustness
            before = cv2.resize(cv2.imread(t['before'], cv2.IMREAD_GRAYSCALE), (1024, 1024))
            fm = gd.fibre_mask_frangi(before)
            fm = cv2.dilate(fm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            
            pa, ga = float((pred > .5).sum()), float((gt > .5).sum())
            pred_on_fibre = float(((pred > .5) & (fm > 0) & (gt < .5)).sum())
            
            rows.append(dict(
                name=os.path.basename(t['after'])[:38],
                gt=ga, pred=pa,
                signed_rel=(pa - ga) / (ga + 1e-6) * 100,
                cover=ga / gt.size * 100,
                pred_fibre_frac=pred_on_fibre / (pa + 1e-6) * 100,
            ))

    # Output analytical table
    rows.sort(key=lambda r: r['cover'])
    print(f"\n{'image':40s}{'cover%':>7}{'gt':>8}{'pred':>8}{'relErr%':>9}{'onFibre%':>9}")
    for r in rows:
        print(f"{r['name']:40s}{r['cover']:7.1f}{r['gt']:8.0f}{r['pred']:8.0f}"
              f"{r['signed_rel']:9.1f}{r['pred_fibre_frac']:9.1f}")

    # Compute systemic metrics
    gt = np.array([r['gt'] for r in rows])
    pr = np.array([r['pred'] for r in rows])
    macro = np.mean(np.abs(pr - gt) / (gt + 1e-6)) * 100
    micro = np.sum(np.abs(pr - gt)) / np.sum(gt) * 100
    bias = np.mean((pr - gt) / (gt + 1e-6)) * 100
    fibre_share = np.mean([r['pred_fibre_frac'] for r in rows])
    lr = linregress(gt, pr)

    print("\n------------------------------------------------------------")
    print(f"Macro Mean |Rel Err|   : {macro:5.1f}%   (Per-image avg)")
    print(f"Micro |Rel Err|        : {micro:5.1f}%   (Pixel-pooled; density-relevant)")
    print(f"Mean SIGNED Rel Err    : {bias:+5.1f}%   (>0 = systematic over-prediction)")
    print(f"Pred Pixels on Fibre   : {fibre_share:5.1f}%   (Artifact robustness)")
    print(f"Area Regression        : Pred = {lr.slope:.2f}*GT + {lr.intercept:.0f}, R2 = {lr.rvalue**2:.3f}")
    print("------------------------------------------------------------")

    # Generate Statistical Figures
    plt.figure(figsize=(7, 7))
    plt.scatter(gt, pr, s=80, alpha=.7)
    lim = [0, max(gt.max(), pr.max()) * 1.05]
    plt.plot(lim, lim, 'r--', label='y=x')
    plt.plot(lim, lr.slope * np.array(lim) + lr.intercept, 'g-',
             label=f'fit R²={lr.rvalue**2:.3f}')
    plt.xlabel('Ground-Truth Area (px)'); plt.ylabel('Predicted Area (px)')
    plt.title('Area Estimation (Out-of-Fold)')
    plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'area_correlation.png'), dpi=200)

    m = (pr + gt) / 2; d = pr - gt
    plt.figure(figsize=(8, 5))
    plt.scatter(m, d, s=80, alpha=.7)
    plt.axhline(d.mean(), color='r', label=f'mean {d.mean():.0f}')
    plt.axhline(d.mean() + 1.96 * d.std(), color='r', ls='--')
    plt.axhline(d.mean() - 1.96 * d.std(), color='r', ls='--')
    plt.xlabel('Mean Area (px)'); plt.ylabel('Pred - GT (px)')
    plt.title('Bland-Altman Plot')
    plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'bland_altman.png'), dpi=200)
    print(f"\nSaved analytical figures to {OUT_DIR}/")


if __name__ == "__main__":
    main()