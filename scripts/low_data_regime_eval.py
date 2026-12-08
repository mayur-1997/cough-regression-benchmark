"""
low_data_regime_eval.py — Low-data regime analysis for ICML workshop paper

Trains MLP-small regression head on subsampled CIDRZ training data.
Evaluates all 5 FMs at 6 training set fractions:
  N = 50, 100, 200, 400, 669 (full)

Usage:
  python low_data_regime_eval.py
  python low_data_regime_eval.py --task cidrzage
  python low_data_regime_eval.py --task cidrzage --n_sizes 50,100,200,400,669

Run from: ~/WFM/foundation_models/OPERA
Output:  cks/logs/regression/low_data/
"""

import argparse
import numpy as np
import os
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from torch.utils.data import DataLoader

# ── import from existing codebase ─────────────────────────────────────────────
import sys
sys.path.insert(0, ".")
from src.model.models_eval import LinearHeadR

# ── config ────────────────────────────────────────────────────────────────────
MODELS = [
    ("operaCT768",  "feature/cidrz_eval/"),
    ("operaCE1280", "feature/cidrz_eval/"),
    ("operaGT384",  "feature/cidrz_eval/"),
    ("HeAR512",     "feature/cidrz_eval/"),
    ("M2D3840",     "feature/cidrz_eval/"),
]

TASK_CONFIG = {
    "cidrzage": {
        "feature_dir": "feature/cidrz_eval/",
        "task_suffix": "age",
        "label_file":  "label_age.npy",
        "split_file":  "split_age.npy",
    },
    "cidrzabnscore": {
        "feature_dir": "feature/cidrz_eval/",
        "task_suffix": "abn_score",
        "label_file":  "label_abn_score.npy",
        "split_file":  "split_abn_score.npy",
    },
}

# ── dataset ───────────────────────────────────────────────────────────────────
class FeatureDatasetR(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data  = data[0]
        self.label = data[1]
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        x     = torch.tensor(self.data[idx],  dtype=torch.float)
        label = torch.tensor(self.label[idx], dtype=torch.float)
        return x, label

# ── LR decay callback ─────────────────────────────────────────────────────────
class DecayLearningRate(pl.Callback):
    def __init__(self, weight=0.97):
        self.weight = weight
    def on_train_start(self, trainer, pl_module):
        self.old_lrs = []
        for optimizer in trainer.optimizers:
            for pg in optimizer.param_groups:
                self.old_lrs.append(pg["lr"])
    def on_train_epoch_end(self, trainer, pl_module):
        for opt_idx, optimizer in enumerate(trainer.optimizers):
            for pg in optimizer.param_groups:
                pg["lr"] = self.old_lrs[opt_idx] * self.weight

# ── core training function ────────────────────────────────────────────────────
def run_regression_low_data(
    feature_dir, use_feature, task_suffix,
    label_file, split_file,
    n_train_subset, seed,
    l2_strength=1e-5, epochs=64, batch_size=64, lr=1e-4,
    head="mlp_small"
):
    """
    Train a regression head on a random subsample of the training set.
    Returns test MAE.
    """
    # load full arrays
    y_set   = np.load(feature_dir + split_file,   allow_pickle=True)
    y_label = np.load(feature_dir + label_file).astype(float).reshape(-1, 1)
    x_data  = np.load(
        feature_dir + f"{use_feature}_feature_{task_suffix}.npy"
    ).squeeze()

    # full splits
    x_train_full = x_data[y_set == "train"]
    y_train_full = y_label[y_set == "train"]
    x_val        = x_data[y_set == "val"]
    y_val        = y_label[y_set == "val"]
    x_test       = x_data[y_set == "test"]
    y_test       = y_label[y_set == "test"]

    # subsample training set
    rng = np.random.RandomState(seed)
    n_available = len(x_train_full)
    n_select    = min(n_train_subset, n_available)
    idx         = rng.choice(n_available, size=n_select, replace=False)
    x_train     = x_train_full[idx]
    y_train     = y_train_full[idx]

    train_mean = float(np.mean(y_train))
    train_std  = float(np.std(y_train)) + 1e-8

    print(f"  Subsample N={n_select}/{n_available} seed={seed} "
          f"feature={use_feature} task={task_suffix}")

    # data loaders
    train_loader = DataLoader(
        FeatureDatasetR((x_train, y_train)),
        batch_size=min(batch_size, n_select), shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        FeatureDatasetR((x_val, y_val)),
        batch_size=256, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        FeatureDatasetR((x_test, y_test)),
        batch_size=256, shuffle=False, num_workers=0
    )

    # model
    dim = x_train.shape[1]
    model = LinearHeadR(
        feat_dim=dim, lr=lr, l2_strength=l2_strength,
        mean=train_mean, std=train_std,
        head=head
    )

    # callbacks
    ckpt_dir = (f"cks/linear/low_data_{task_suffix}/"
                f"{head}_{use_feature}_n{n_select}_s{seed}")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_cb = ModelCheckpoint(
        monitor="valid_MAE", mode="min", dirpath=ckpt_dir,
        filename=f"{head}_{use_feature}_n{n_select}_s{seed}"
                 f"-{{epoch:02d}}-{{valid_MAE:.3f}}"
    )
    early_stop = EarlyStopping(
        monitor="valid_MAE", min_delta=0.001, patience=10, mode="min"
    )
    lr_decay = DecayLearningRate(weight=0.97)

    trainer = pl.Trainer(
        max_epochs=epochs, callbacks=[ckpt_cb, early_stop, lr_decay],
        gradient_clip_val=1.0, log_every_n_steps=1,
        enable_progress_bar=False, logger=False
    )
    trainer.fit(model, train_loader, val_loader)
    test_res = trainer.test(dataloaders=test_loader, verbose=False)
    mae = test_res[0]["test_MAE"]
    print(f"  → test MAE = {mae:.4f}")
    return mae


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task",    default="cidrzage",
                        choices=list(TASK_CONFIG.keys()))
    parser.add_argument("--n_sizes", default="50,100,200,400,669",
                        help="Comma-separated training set sizes")
    parser.add_argument("--seeds",   default="0,1,2",
                        help="Comma-separated random seeds")
    parser.add_argument("--head",    default="mlp_small",
                        choices=["linear", "mlp_small", "mlp"])
    args = parser.parse_args()

    n_sizes = [int(x) for x in args.n_sizes.split(",")]
    seeds   = [int(x) for x in args.seeds.split(",")]
    cfg     = TASK_CONFIG[args.task]

    log_dir = "cks/logs/regression/low_data"
    os.makedirs(log_dir, exist_ok=True)
    log_path = f"{log_dir}/{args.task}_{args.head}.log"

    results = {}  # {(feature, n): [mae_seed0, mae_seed1, ...]}

    for use_feature, feature_dir in MODELS:
        for n in n_sizes:
            key = (use_feature, n)
            results[key] = []
            for seed in seeds:
                log_line = (f"task={args.task} feature={use_feature} "
                            f"n={n} seed={seed} head={args.head}")
                print(f"\n{'='*55}")
                print(log_line)
                print('='*55)

                mae = run_regression_low_data(
                    feature_dir   = cfg["feature_dir"],
                    use_feature   = use_feature,
                    task_suffix   = cfg["task_suffix"],
                    label_file    = cfg["label_file"],
                    split_file    = cfg["split_file"],
                    n_train_subset= n,
                    seed          = seed,
                    head          = args.head,
                )
                results[key].append(mae)

                with open(log_path, "a") as f:
                    f.write(f"{log_line} mae={mae:.4f}\n")

    # ── summary table ──────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"SUMMARY — task={args.task} head={args.head}")
    print(f"{'Feature':<15} " + " ".join(f"N={n:>5}" for n in n_sizes))
    print("-"*65)

    with open(log_path, "a") as f:
        f.write(f"\nSUMMARY task={args.task} head={args.head}\n")
        f.write(f"{'Feature':<15} " +
                " ".join(f"N={n:>5}" for n in n_sizes) + "\n")

        for use_feature, _ in MODELS:
            row = f"{use_feature:<15}"
            for n in n_sizes:
                maes = results[(use_feature, n)]
                mean = np.mean(maes)
                std  = np.std(maes)
                row += f"  {mean:.3f}±{std:.3f}"
            print(row)
            f.write(row + "\n")

    print(f"\nLog saved to: {log_path}")


if __name__ == "__main__":
    main()