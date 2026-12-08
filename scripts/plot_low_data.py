"""
plot_low_data.py — Learning curve figure for ICML workshop paper
Run from: ~/WFM/foundation_models/OPERA
Output: figures/low_data_cidrz_age.pdf
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
})

# ── data ──────────────────────────────────────────────────────────────────────
ns = [50, 100, 200, 400, 669]

means = {
    "Opera-CT":  [10.581, 10.590, 10.569, 10.431, 10.431],
    "Opera-CE":  [10.509, 10.582, 10.547, 10.382, 10.558],
    "Opera-GT":  [10.514, 10.587, 10.482, 10.375, 10.431],
    "HeAR":      [10.356, 10.333, 10.333, 10.312, 10.337],
    "M2D+RESP":  [10.409, 10.391, 10.348, 10.301, 10.415],
}
stds = {
    "Opera-CT":  [0.137, 0.048, 0.157, 0.071, 0.029],
    "Opera-CE":  [0.213, 0.003, 0.175, 0.026, 0.122],
    "Opera-GT":  [0.220, 0.059, 0.063, 0.015, 0.055],
    "HeAR":      [0.105, 0.037, 0.091, 0.049, 0.035],
    "M2D+RESP":  [0.193, 0.039, 0.018, 0.043, 0.079],
}

colors = {
    "Opera-CT":  "#4878CF",
    "Opera-CE":  "#6ACC65",
    "Opera-GT":  "#D65F5F",
    "HeAR":      "#B47CC7",
    "M2D+RESP":  "#C4AD66",
}
markers = {
    "Opera-CT":  "o",
    "Opera-CE":  "s",
    "Opera-GT":  "^",
    "HeAR":      "D",
    "M2D+RESP":  "P",
}

# ── plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(3.5, 2.6))

for model in means:
    m = np.array(means[model])
    s = np.array(stds[model])
    ax.plot(ns, m, marker=markers[model], color=colors[model],
            linewidth=1.4, markersize=5, label=model)
    ax.fill_between(ns, m-s, m+s, alpha=0.12, color=colors[model])

ax.set_xlabel("Training set size ($N_{\\mathrm{train}}$)")
ax.set_ylabel("Test MAE (yr)")
ax.set_title("CIDRZ Age Regression: Low-Data Regime", fontsize=9)
ax.set_xticks(ns)
ax.set_xticklabels(["50", "100", "200", "400", "669\n(full)"])
ax.set_ylim(10.15, 10.85)
ax.legend(loc="upper right", framealpha=0.9, ncol=1)
ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/low_data_cidrz_age.pdf", bbox_inches="tight")
plt.savefig("figures/low_data_cidrz_age.png", bbox_inches="tight", dpi=300)
print("Saved: figures/low_data_cidrz_age.pdf")
print("Saved: figures/low_data_cidrz_age.png")