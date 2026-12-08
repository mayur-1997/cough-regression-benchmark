"""
linear_eval_regression_v1.py — Regression evaluation for ICML workshop paper
All 5 models | 6 regression tasks | 5-seed mean ± std | MAE metric

Regression tasks:
  cidrzbmi       CIDRZ BMI          (already done — reuses existing results)
  cidrzage       CIDRZ Age
  cidrzabnscore  CIDRZ X-ray abnormality score
  cidrztbscore   CIDRZ TB probability score
  coswaraage     Coswara Age
  coughvidagereg CoughVID Age (continuous)

Usage:
  python src/benchmark/linear_eval_regression_v1.py \
      --task cidrzage --pretrain HeAR --dim 512

  python src/benchmark/linear_eval_regression_v1.py \
      --task cidrzabnscore --pretrain operaCT --dim 768

Run from: ~/WFM/foundation_models/OPERA
"""
import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from torch.utils.data import DataLoader
from src.model.models_eval import LinearHeadR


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


class DecayLearningRate(pl.Callback):
    def __init__(self, weight=0.97):
        self.old_lrs = []
        self.weight  = weight

    def on_train_start(self, trainer, pl_module):
        for optimizer in trainer.optimizers:
            self.old_lrs.append([g["lr"] for g in optimizer.param_groups])

    def on_train_epoch_end(self, trainer, pl_module):
        for opt_idx, optimizer in enumerate(trainer.optimizers):
            new_lrs = []
            for p_idx, pg in enumerate(optimizer.param_groups):
                new_lr = self.old_lrs[opt_idx][p_idx] * self.weight
                pg["lr"] = new_lr
                new_lrs.append(new_lr)
            self.old_lrs[opt_idx] = new_lrs


# =============================================================================
# GENERIC REGRESSION EVALUATION — used by all 6 tasks
# =============================================================================

def run_regression(feature_dir, use_feature, task_suffix, ckpt_dir,
                   l2_strength=1e-5, epochs=64, lr=1e-4, batch_size=64, head="linear"):
    """
    Generic regression runner — loads features/labels/splits and trains LinearHeadR.
    Returns test MAE.

    feature_dir : e.g. "feature/cidrz_eval/"
    use_feature : e.g. "HeAR512"
    task_suffix : e.g. "age"  → loads label_age.npy, split_age.npy, HeAR512_feature_age.npy
    ckpt_dir    : checkpoint save directory
    """
    y_set   = np.load(feature_dir + f"split_{task_suffix}.npy",                  allow_pickle=True)
    y_label = np.load(feature_dir + f"label_{task_suffix}.npy").astype(float).reshape(-1, 1)
    x_data  = np.load(feature_dir + f"{use_feature}_feature_{task_suffix}.npy").squeeze()

    feat_dim = x_data.shape[1]

    x_train = x_data[y_set == "train"];  y_train = y_label[y_set == "train"]
    x_val   = x_data[y_set == "val"];    y_val   = y_label[y_set == "val"]
    x_test  = x_data[y_set == "test"];   y_test  = y_label[y_set == "test"]

    train_mean = float(np.mean(y_train))
    train_std  = float(np.std(y_train))

    print(f"  Train N={len(x_train)} Val N={len(x_val)} Test N={len(x_test)}")
    print(f"  Target: mean={train_mean:.3f} std={train_std:.3f}")

    train_loader = DataLoader(FeatureDatasetR((x_train, y_train)),
                              batch_size=batch_size, num_workers=2, shuffle=True)
    val_loader   = DataLoader(FeatureDatasetR((x_val,   y_val)),
                              batch_size=batch_size, num_workers=2, shuffle=False)
    test_loader  = DataLoader(FeatureDatasetR((x_test,  y_test)),
                              batch_size=batch_size, shuffle=False, num_workers=2)

    model = LinearHeadR(feat_dim=feat_dim, output_dim=1,
                        l2_strength=l2_strength, head=head,
                        mean=train_mean, std=train_std)

    checkpoint_callback = ModelCheckpoint(
        monitor="valid_MAE", mode="min", dirpath=ckpt_dir,
        filename="_".join([head, use_feature, str(batch_size), str(lr),
                           str(epochs), str(l2_strength)]) + "-{epoch:02d}-{valid_MAE:.3f}"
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
    mae = test_res[0]["test_MAE"]
    return float(mae)


# =============================================================================
# TASK FUNCTIONS — one per regression task, same pattern as classification
# =============================================================================

def linear_evaluation_cidrz_bmi(use_feature="HeAR512", l2_strength=1e-5, epochs=64,
                                  lr=1e-4, batch_size=64, head="linear"):
    print("*" * 48)
    print(f"CIDRZ BMI regression feature={use_feature}")
    mae = run_regression("feature/cidrz_eval/", use_feature, "bmi",
                         "cks/linear/cidrz_bmi/",
                         l2_strength, epochs, lr, batch_size, head)
    print(f"finished CIDRZ BMI feature={use_feature} MAE={mae:.3f}")
    return mae


def linear_evaluation_cidrz_age(use_feature="HeAR512", l2_strength=1e-5, epochs=64,
                                  lr=1e-4, batch_size=64, head="linear"):
    print("*" * 48)
    print(f"CIDRZ AGE regression feature={use_feature}")
    mae = run_regression("feature/cidrz_eval/", use_feature, "age",
                         "cks/linear/cidrz_age/",
                         l2_strength, epochs, lr, batch_size, head)
    print(f"finished CIDRZ AGE feature={use_feature} MAE={mae:.3f}")
    return mae


def linear_evaluation_cidrz_abn_score(use_feature="HeAR512", l2_strength=1e-5, epochs=64,
                                        lr=1e-4, batch_size=64, head="linear"):
    print("*" * 48)
    print(f"CIDRZ ABN_SCORE regression feature={use_feature}")
    mae = run_regression("feature/cidrz_eval/", use_feature, "abn_score",
                         "cks/linear/cidrz_abn_score/",
                         l2_strength, epochs, lr, batch_size, head)
    print(f"finished CIDRZ ABN_SCORE feature={use_feature} MAE={mae:.3f}")
    return mae


def linear_evaluation_cidrz_tb_score(use_feature="HeAR512", l2_strength=1e-5, epochs=64,
                                       lr=1e-4, batch_size=64, head="linear"):
    print("*" * 48)
    print(f"CIDRZ TB_SCORE regression feature={use_feature}")
    mae = run_regression("feature/cidrz_eval/", use_feature, "tb_score",
                         "cks/linear/cidrz_tb_score/",
                         l2_strength, epochs, lr, batch_size, head)
    print(f"finished CIDRZ TB_SCORE feature={use_feature} MAE={mae:.3f}")
    return mae


def linear_evaluation_coswara_age(use_feature="HeAR512", l2_strength=1e-5, epochs=64,
                                    lr=1e-4, batch_size=64, head="linear"):
    print("*" * 48)
    print(f"Coswara AGE regression feature={use_feature}")
    # Coswara stores files with modality suffix
    feature_dir = "feature/coswara_new_eval/"
    suffix      = "age_cough-shallow"
    mae = run_regression(feature_dir, use_feature, suffix,
                         "cks/linear/coswara_age/",
                         l2_strength, epochs, lr, batch_size, head)
    print(f"finished Coswara AGE feature={use_feature} MAE={mae:.3f}")
    return mae


def linear_evaluation_coughvid_age_reg(use_feature="HeAR512", l2_strength=1e-5, epochs=64,
                                         lr=1e-4, batch_size=64, head="linear"):
    print("*" * 48)
    print(f"CoughVID AGE_REG regression feature={use_feature}")
    mae = run_regression("feature/coughvid_new_eval/", use_feature, "age_reg",
                         "cks/linear/coughvid_age_reg/",
                         l2_strength, epochs, lr, batch_size, head)
    print(f"finished CoughVID AGE_REG feature={use_feature} MAE={mae:.3f}")
    return mae


# =============================================================================
# MAIN — follows linear_eval_v1.py pattern exactly
# =============================================================================

TASK_FN = {
    "cidrzbmi":       linear_evaluation_cidrz_bmi,
    "cidrzage":       linear_evaluation_cidrz_age,
    "cidrzabnscore":  linear_evaluation_cidrz_abn_score,
    "cidrztbscore":   linear_evaluation_cidrz_tb_score,
    "coswaraage":     linear_evaluation_coswara_age,
    "coughvidagereg": linear_evaluation_coughvid_age_reg,
}

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--task",        type=str, required=True,
                        choices=list(TASK_FN.keys()))
    parser.add_argument("--pretrain",    type=str, default="HeAR")
    parser.add_argument("--dim",         type=int, default=512)
    parser.add_argument("--lr",          type=float, default=1e-4)
    parser.add_argument("--l2_strength", type=float, default=1e-5)
    # parser.add_argument("--head",        type=str,  default="linear")
    parser.add_argument("--head",        type=str,  default="linear",
                    choices=["linear", "mlp", "mlp_small"])
    parser.add_argument("--n_run",       type=int,  default=5)
    args = parser.parse_args()

    feature = args.pretrain
    if feature not in ["vggish", "opensmile", "clap", "audiomae"]:
        feature += str(args.dim)

    fn     = TASK_FN[args.task]
    MAEs   = []

    for seed in range(args.n_run):
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        mae = fn(use_feature=feature, epochs=64,
                 l2_strength=args.l2_strength, lr=args.lr,
                 batch_size=64, head=args.head)
        MAEs.append(mae)

    print("=" * 48)
    print(MAEs)
    print(f"Five times mean task {args.task} feature {feature} results: "
          f"auc mean {np.mean(MAEs):.3f} ± {np.std(MAEs):.3f}")
    print("=" * 48)