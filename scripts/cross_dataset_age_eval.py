"""
cross_dataset_age_eval.py — Cross-dataset age regression generalisation
Trains on one dataset (full data), tests on another (full data).
Uses the best head from within-dataset experiments: mlp_small.

6 cross-dataset pairs × 5 models = 30 experiments
Plus 3 within-dataset results for reference (already computed).

Cross-dataset pairs:
  CoughVID → Coswara   (large → medium)
  CoughVID → CIDRZ     (large → small)
  Coswara  → CoughVID  (medium → large)
  Coswara  → CIDRZ     (medium → small)
  CIDRZ    → CoughVID  (small → large)
  CIDRZ    → Coswara   (small → medium)

Usage:
  python src/benchmark/cross_dataset_age_eval.py \
      --train coughvid --test coswara --pretrain HeAR --dim 512

Run from: ~/WFM/foundation_models/OPERA
"""
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from torch.utils.data import DataLoader, random_split
from src.model.models_eval import LinearHeadR


class FeatureDatasetR(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data  = data[0]
        self.label = data[1]
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        return (torch.tensor(self.data[idx],  dtype=torch.float),
                torch.tensor(self.label[idx], dtype=torch.float))


class DecayLearningRate(pl.Callback):
    def __init__(self, weight=0.97):
        self.old_lrs = []; self.weight = weight
    def on_train_start(self, trainer, pl_module):
        for opt in trainer.optimizers:
            self.old_lrs.append([g["lr"] for g in opt.param_groups])
    def on_train_epoch_end(self, trainer, pl_module):
        for oi, opt in enumerate(trainer.optimizers):
            new = []
            for pi, pg in enumerate(opt.param_groups):
                pg["lr"] = self.old_lrs[oi][pi] * self.weight
                new.append(pg["lr"])
            self.old_lrs[oi] = new


# Dataset configs
DATASETS = {
    "cidrz": {
        "feature_dir": "feature/cidrz_eval/",
        "label_file":  "label_age.npy",
        "split_file":  "split_age.npy",
        "feat_suffix": "_feature_age.npy",
    },
    "coswara": {
        "feature_dir": "feature/coswara_new_eval/",
        "label_file":  "label_age_cough-shallow.npy",
        "split_file":  "split_age_cough-shallow.npy",
        "feat_suffix": "_feature_age_cough-shallow.npy",
    },
    "coughvid": {
        "feature_dir": "feature/coughvid_new_eval/",
        "label_file":  "label_age_reg.npy",
        "split_file":  "split_age_reg.npy",
        "feat_suffix": "_feature_age_reg.npy",
    },
}


def load_dataset(dataset_name, use_feature, split=None):
    """Load features and labels for a dataset.
    split: None=all data, 'train'/'val'/'test'=subset by split file.
    """
    cfg = DATASETS[dataset_name]
    feat_dir = cfg["feature_dir"]
    x = np.load(feat_dir + use_feature + cfg["feat_suffix"]).squeeze()
    y = np.load(feat_dir + cfg["label_file"]).astype(float).reshape(-1, 1)
    if split is not None:
        s = np.load(feat_dir + cfg["split_file"], allow_pickle=True)
        mask = s == split
        x, y = x[mask], y[mask]
    return x, y


def cross_dataset_eval(train_ds, test_ds, use_feature,
                       l2_strength=1e-5, epochs=64, lr=1e-4,
                       batch_size=64, head="mlp_small"):
    """Train on train_ds (train split), validate on train_ds (val split),
    test on test_ds (all data).
    """
    print(f"  Train on {train_ds} → Test on {test_ds} | {use_feature}")

    x_train, y_train = load_dataset(train_ds, use_feature, split="train")
    x_val,   y_val   = load_dataset(train_ds, use_feature, split="val")
    x_test,  y_test  = load_dataset(test_ds,  use_feature, split=None)

    train_mean = float(np.mean(y_train))
    train_std  = float(np.std(y_train))
    feat_dim   = x_train.shape[1]

    print(f"  Train N={len(x_train)} Val N={len(x_val)} Test N={len(x_test)}")
    print(f"  Train mean={train_mean:.1f} std={train_std:.1f}")

    train_loader = DataLoader(FeatureDatasetR((x_train, y_train)),
                              batch_size=batch_size, num_workers=2, shuffle=True)
    val_loader   = DataLoader(FeatureDatasetR((x_val,   y_val)),
                              batch_size=batch_size, num_workers=2, shuffle=False)
    test_loader  = DataLoader(FeatureDatasetR((x_test,  y_test)),
                              batch_size=batch_size, shuffle=False, num_workers=2)

    model = LinearHeadR(feat_dim=feat_dim, output_dim=1,
                        l2_strength=l2_strength, head=head,
                        mean=train_mean, std=train_std)

    import os
    ckpt_dir = f"cks/linear/cross_{train_ds}_to_{test_ds}/"
    os.makedirs(ckpt_dir, exist_ok=True)
    checkpoint_callback = ModelCheckpoint(
        monitor="valid_MAE", mode="min", dirpath=ckpt_dir,
        filename="_".join([head, use_feature, train_ds, test_ds]) + "-{epoch:02d}-{valid_MAE:.3f}"
    )
    early_stop = EarlyStopping(monitor="valid_MAE", min_delta=0.001,
                               patience=10, mode="min")

    trainer = pl.Trainer(
        max_epochs=epochs, accelerator="gpu", devices=1, logger=False,
        callbacks=[DecayLearningRate(weight=0.97), checkpoint_callback, early_stop],
        gradient_clip_val=1.0, log_every_n_steps=1, enable_progress_bar=False
    )
    trainer.fit(model, train_loader, val_loader)
    test_res = trainer.test(dataloaders=test_loader)
    mae = float(test_res[0]["test_MAE"])
    print(f"  MAE={mae:.3f}")
    return mae


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--train",       required=True,
                        choices=["cidrz", "coswara", "coughvid"])
    parser.add_argument("--test",        required=True,
                        choices=["cidrz", "coswara", "coughvid"])
    parser.add_argument("--pretrain",    default="HeAR")
    parser.add_argument("--dim",         type=int, default=512)
    parser.add_argument("--head",        default="mlp_small",
                        choices=["linear", "mlp_small", "mlp"])
    parser.add_argument("--lr",          type=float, default=1e-4)
    parser.add_argument("--l2_strength", type=float, default=1e-5)
    parser.add_argument("--n_run",       type=int, default=5)
    args = parser.parse_args()

    assert args.train != args.test, "Train and test datasets must differ"

    feature = args.pretrain
    if feature not in ["vggish", "opensmile", "clap", "audiomae"]:
        feature += str(args.dim)

    MAEs = []
    for seed in range(args.n_run):
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        mae = cross_dataset_eval(
            args.train, args.test, feature,
            l2_strength=args.l2_strength, epochs=64,
            lr=args.lr, batch_size=64, head=args.head
        )
        MAEs.append(mae)

    print("=" * 48)
    print(MAEs)
    print(f"Five times mean cross {args.train}→{args.test} feature {feature} "
          f"results: auc mean {np.mean(MAEs):.3f} ± {np.std(MAEs):.3f}")
    print("=" * 48)