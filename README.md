# Beyond Classification: A Cough Regression Benchmark for Respiratory Foundation Models

Code for **Beyond Classification**, a multi-model benchmark of how well respiratory audio foundation models **predict continuous health values from cough sounds**: age, BMI, chest X-ray abnormality score and TB probability score.

> **Paper:** M. Sanap, P. Desikan, E. Lobaton. *Beyond Classification: A Cough Regression Benchmark for Respiratory Acoustic Foundation Models.* ICML 2026 Workshop on Structured Data for Health (SD4H). [arXiv:2606.15436](https://arxiv.org/abs/2606.15436)

![Cough regression benchmark pipeline](docs/pipeline.png)

## How it works

Respiratory foundation models are usually tested on classification (is this cough from a sick person?). In settings where scales, birth records or X-rays are unavailable, a passive estimate of **age or BMI from a cough** could support triage. This benchmark measures whether today's models can do it:

1. **Data.** Cough recordings from three datasets: **CIDRZ** (about 1,049 smartphone coughs from a TB clinic in Zambia, with clinical labels), **Coswara** (about 2,560 remotely collected coughs from India) and **CoughVID** (about 6,858 crowdsourced coughs). All audio is resampled to 16 kHz mono and padded or trimmed to 2 s.
2. **Targets.** Age on all three datasets; BMI, chest X-ray abnormality score and TB probability score on CIDRZ (six targets in total).
3. **Frozen foundation models.** **OPERA-CT, OPERA-CE, OPERA-GT, HeAR and M2D+RESP** embed every clip once; the embeddings are reused for every experiment.
4. **Regression heads.** Three heads are compared on top of the frozen embeddings: a **linear probe**, an **MLP-small** (one 256-unit hidden layer, ReLU, 0.3 dropout) and a **full MLP**, trained with Adam and MSE loss with early stopping on validation MAE, averaged over 5 seeds.
5. **Protocol.** Subject-disjoint 64/16/20 splits for CIDRZ and Coswara, and the official split for CoughVID. Every result is compared with a **mean-predictor baseline** (MAD).

## Results

**Within-dataset MAE** (MLP-small, mean ± std over 5 seeds; lower is better):

| Target | Unit | Baseline | OPERA-CT | OPERA-CE | OPERA-GT | HeAR | M2D+RESP |
|---|---|---|---|---|---|---|---|
| CIDRZ age | yr | 10.35 | 10.52 ± 0.08 | 10.51 ± 0.09 | 10.49 ± 0.07 | 10.29 ± 0.04 † | 10.40 ± 0.05 |
| CIDRZ BMI | kg/m² | 3.74 | 3.60 ± 0.01 | 3.60 ± 0.01 | 3.67 ± 0.01 | 3.60 ± 0.02 † | 3.63 ± 0.02 |
| CIDRZ X-ray abnormality | score | 0.325 | 0.327 ± 0.001 | 0.325 ± 0.001 | 0.316 ± 0.001 | 0.328 ± 0.001 † | 0.320 ± 0.004 |
| CIDRZ TB probability | score | 0.205 | 0.189 ± 0.001 | 0.191 ± 0.000 | 0.190 ± 0.000 | 0.188 ± 0.001 † | 0.192 ± 0.001 |
| Coswara age | yr | 11.31 | 10.25 ± 0.02 | 10.44 ± 0.01 | 10.16 ± 0.04 | **9.12 ± 0.07** | 9.58 ± 0.06 |
| CoughVID age | yr | 10.29 | 9.79 ± 0.01 | 9.88 ± 0.02 | 9.62 ± 0.03 | **9.61 ± 0.02** | 9.79 ± 0.02 |

† HeAR's CIDRZ results may overlap with its pretraining data, so they are excluded from headline claims.

**Cross-dataset age transfer** (train on one dataset, test on another; best model per row):

| Train → test | Model | Cross MAE | Within MAE | Gap (yr) |
|---|---|---|---|---|
| CoughVID → CIDRZ | OPERA-CE | 10.34 | 10.51 | −0.17 |
| Coswara → CIDRZ | OPERA-CE | 10.54 | 10.51 | +0.03 |
| Coswara → CoughVID | OPERA-CT | 10.42 | 9.79 | +0.63 |
| CoughVID → Coswara | HeAR | 10.05 | 9.12 | +0.94 |
| CIDRZ → CoughVID | HeAR | 10.54 | 9.61 | +0.94 |
| CIDRZ → Coswara | HeAR | 11.55 | 9.12 | +2.43 |

**Low-data regime** (CIDRZ age, MLP-small, 3-seed mean; MAE in years vs. number of training samples):

| Model | N = 50 | 100 | 200 | 400 | 669 |
|---|---|---|---|---|---|
| OPERA-CT | 10.58 | 10.59 | 10.57 | 10.43 | 10.43 |
| OPERA-CE | 10.51 | 10.58 | 10.55 | 10.38 | 10.56 |
| OPERA-GT | 10.51 | 10.59 | 10.48 | 10.38 | 10.43 |
| HeAR | 10.36 | 10.33 | 10.33 | 10.31 | 10.34 |
| M2D+RESP | 10.41 | 10.39 | 10.35 | 10.30 | 10.42 |

**Key findings**

- The **MLP-small** head beats the mean-predictor baseline on every task and beats the linear probe in **23 of 30** model–task combinations; the full MLP overfits the small clinical datasets.
- **HeAR** leads age regression on Coswara (9.12 yr) and CoughVID (9.61 yr).
- **OPERA-GT** (generative pretraining) beats OPERA-CT (contrastive) on age across all three datasets.
- **HeAR and M2D+RESP** reach near-full performance with only **50 training samples**, while OPERA models need about 400.
- **Transfer is asymmetric:** training on large CoughVID helps on CIDRZ, but training on small CIDRZ costs up to 2.43 years on Coswara.

## Repository layout

```
scripts/
  linear_eval_regression_v1.py   within-dataset regression with linear / MLP-small / MLP heads
  cross_dataset_age_eval.py      train on one dataset, test age on another
  low_data_regime_eval.py        training-set-size sweep (N = 50 … 669)
  plot_low_data.py               draws the low-data figure
patches/                         small changes to OPERA (model loading, Coswara processing)
environment_opera.yml            conda environment
docs/                            figures
```

## Running it

This repo builds on the [OPERA](https://github.com/evelyn0414/OPERA) benchmark code; embeddings are extracted with OPERA's feature-extraction scripts first.

```bash
# 1. OPERA + this repo's changes
git clone https://github.com/evelyn0414/OPERA.git
cd OPERA
git apply ../cough-regression-benchmark/patches/models_eval.patch
git apply ../cough-regression-benchmark/patches/coswara_processing.patch
cp ../cough-regression-benchmark/scripts/{linear_eval_regression_v1,cross_dataset_age_eval,low_data_regime_eval}.py src/benchmark/
cp ../cough-regression-benchmark/scripts/plot_low_data.py .

# 2. Environment
conda env create -n opera -f ../cough-regression-benchmark/environment_opera.yml
conda activate opera

# 3. Experiments (run from the OPERA folder; see --help on each script)
python src/benchmark/linear_eval_regression_v1.py --task cidrzage --pretrain HeAR --dim 512
python src/benchmark/cross_dataset_age_eval.py --help
python src/benchmark/low_data_regime_eval.py --task cidrzage --n_sizes 50,100,200,400,669
python plot_low_data.py
```

### Data

No audio, embeddings or labels are included. Get each dataset from its official source under its own license; the OPERA repository lists sources and access terms for Coswara and CoughVID. CIDRZ is available from its provider on request.

## Citation

```bibtex
@inproceedings{sanap2026beyond,
  title     = {Beyond Classification: A Cough Regression Benchmark for Respiratory Acoustic Foundation Models},
  author    = {Sanap, Mayur and Desikan, Prasanna and Lobaton, Edgar},
  booktitle = {ICML Workshop on Structured Data for Health (SD4H)},
  year      = {2026},
  eprint    = {2606.15436},
  archivePrefix = {arXiv}
}
```

## Acknowledgements

Built on [OPERA](https://github.com/evelyn0414/OPERA) (MIT), with the HeAR and M2D foundation models. Work done at Centific Global Solutions and North Carolina State University.
