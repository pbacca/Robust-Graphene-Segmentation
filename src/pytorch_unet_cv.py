"""
pytorch_unet_cv.py

Core training pipeline for robust macroscopic graphene segmentation.
Utilizes an ImageNet-pretrained ResNet18 encoder within a U-Net architecture.
Implements a custom Masked BCE + Soft Dice loss to handle epistemic uncertainty
at optical diffraction boundaries and actively suppress background fiber artifacts.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
import segmentation_models_pytorch as smp
import graphene_data as gd

# ----------------- CONFIGURATION -----------------
# Explicit paths for sample data reproducibility
DATA_ROOT = "../data"
BEFORE_DIR = os.path.join(DATA_ROOT, "sample_images")
AFTER_DIR  = os.path.join(DATA_ROOT, "sample_images") 
MASK_DIR   = os.path.join(DATA_ROOT, "sample_masks")
OUT_DIR    = "../results"

PATCH = 256
PATCHES_PER_IMAGE = 8
EPOCHS = 60
LR = 1e-4
POS_WEIGHT = 2.0  # Up-weight sparse graphene pixels to counteract class imbalance
N_FOLDS = 5
SEED = 42

# Hardware Acceleration: Fallback cascade for MPS (Apple Silicon) -> CUDA -> CPU
DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if torch.backends.mps.is_available() else "cpu")
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------- DATASET & LOSS -----------------
class PatchDataset(Dataset):
    """Dynamic random patch generator from RAM-cached prepared samples."""
    def __init__(self, prepared, patches_per_image=PATCHES_PER_IMAGE, augment=True):
        self.prepared = prepared
        self.n = patches_per_image
        self.augment = augment

    def __len__(self):
        return len(self.prepared) * self.n

    def __getitem__(self, idx):
        s = self.prepared[idx % len(self.prepared)]
        pi, pm, pg = gd.random_patch(s, patch=PATCH, augment=self.augment)
        x = torch.from_numpy(pi.transpose(2, 0, 1)).float()
        y = torch.from_numpy(pm[None]).float()
        # Weight mask: Defines valid regions, actively ignores boundary ambiguity zones
        w = torch.from_numpy((1.0 - pg)[None]).float()
        return x, y, w

class MaskedBCEDice(nn.Module):
    """
    Custom Loss Function addressing optical diffraction limits (Abbe Limit).
    Computes BCE and Soft Dice exclusively on 'valid' pixels, preventing the model 
    from being penalized by inherent labeling noise at fuzzy cluster boundaries.
    """
    def __init__(self, pos_weight=POS_WEIGHT):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits, y, valid):
        p = torch.sigmoid(logits)
        
        bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none')
        pix_w = (y * self.pos_weight + (1 - y)) * valid
        bce = (bce * pix_w).sum() / (pix_w.sum() + 1e-6)
        
        pv, yv = p * valid, y * valid
        inter = (pv * yv).sum()
        dice = 1 - (2 * inter + 1) / (pv.sum() + yv.sum() + 1)
        
        return bce + dice

# ----------------- EVALUATION & MAIN LOOP -----------------
@torch.no_grad()
def evaluate(model, prepared):
    model.eval()
    dices, bt_dices, area_errs = [], [], []
    for s in prepared:
        x = torch.from_numpy(s['img'].transpose(2, 0, 1))[None].float().to(DEVICE)
        prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
        pred = (prob > 0.5).astype(np.float32)
        gt = s['mask']
        
        valid = 1.0 - s['ignore']
        d = gd.dice_np(pred * valid, gt * valid)
        dices.append(d)
        # Emphasize Boundary-Tolerant Dice as the primary metric for topological accuracy
        bt_dices.append(gd.boundary_tolerant_dice(pred, gt, tol=5))
        area_errs.append(gd.area_metrics(pred, gt)['rel_err_pct'])
        
    return float(np.mean(dices)), float(np.mean(bt_dices)), float(np.mean(area_errs))

def build_model():
    return smp.Unet(encoder_name="resnet18", encoder_weights="imagenet",
                    in_channels=3, classes=1).to(DEVICE)

def main():
    manifest = gd.build_manifest(BEFORE_DIR, AFTER_DIR, MASK_DIR)
    prepared_all, kept = [], []
    
    # Pre-process and cache to eliminate I/O bottlenecks during patching
    for t in manifest:
        s = gd.prepare_sample(t, size=1024, add_fibre_to_ignore=True)
        if s is not None:
            prepared_all.append(s); kept.append(t)

    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_rows = []
    
    for fold, (tr, va) in enumerate(kf.split(prepared_all)):
        tr_prep = [prepared_all[i] for i in tr]
        va_prep = [prepared_all[i] for i in va]

        dl = DataLoader(PatchDataset(tr_prep, augment=True), batch_size=4, shuffle=True)
        model = build_model()
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'max', factor=0.5, patience=6)
        crit = MaskedBCEDice()

        best = {'dice': -1}
        for ep in range(EPOCHS):
            model.train()
            for x, y, w in dl:
                x, y, w = x.to(DEVICE), y.to(DEVICE), w.to(DEVICE)
                opt.zero_grad()
                loss = crit(model(x), y, w)
                loss.backward(); opt.step()
                
            d, bt, ae = evaluate(model, va_prep)
            sched.step(d)
            
            if d > best['dice']:
                best = {'dice': d, 'bt_dice': bt, 'area_err': ae, 'epoch': ep}
                torch.save(model.state_dict(), os.path.join(OUT_DIR, f"best_fold{fold}.pt"))
                
        fold_rows.append(best)

    ds = np.array([r['dice'] for r in fold_rows])
    bts = np.array([r['bt_dice'] for r in fold_rows])
    
    with open(os.path.join(OUT_DIR, "cv_summary.txt"), "w") as f:
        f.write(f"Boundary-Tolerant Dice {bts.mean():.4f}+-{bts.std():.4f}\n")

if __name__ == "__main__":
    main()