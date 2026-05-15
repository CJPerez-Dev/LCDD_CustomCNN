"""
Rebuild figures from `run_artifacts/` without retraining (requires prior `lcd_extended_pipeline.py` run).

Reads: scores.npz, cv_fold_histories.json, test_metrics_table.json, hparams.json,
        fold_model_states.pt, test_dataset is NOT saved — Grad-CAM cannot be regenerated here
        without the full preprocessing stack.

For ROC + loss curves + metrics table only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent
ART = ROOT / "run_artifacts"
FIG = ROOT / "figures_report"


def main() -> None:
    os.chdir(ROOT)
    z = np.load(ART / "scores.npz")
    test_targets = z["test_targets"]
    p_test = z["test_probs_malignant"]
    with open(ART / "test_metrics_table.json", encoding="utf-8") as f:
        metrics_row = json.load(f)
    with open(ART / "cv_fold_histories.json", encoding="utf-8") as f:
        histories = json.load(f)

    FIG.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(test_targets, p_test)
    fig_roc, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {metrics_row['auc_roc']:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.35)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Held-out test — ROC (ensemble mean logits)")
    ax.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(FIG / "09_auc_roc_test_only.png", dpi=150)
    plt.close(fig_roc)

    keys = ["train_loss", "val_loss"]
    max_ep = max(len(h) for h in histories)
    n_f = len(histories)
    mats = {k: np.full((n_f, max_ep), np.nan) for k in keys}
    epochs_grid = np.arange(1, max_ep + 1)
    for fi, hist in enumerate(histories):
        for row in hist:
            ep = int(row["epoch"]) - 1
            for k in keys:
                if k in row:
                    mats[k][fi, ep] = float(row[k])

    def nms(m):
        return np.nanmean(m, axis=0), np.nanstd(m, axis=0)

    mean_tr, std_tr = nms(mats["train_loss"])
    mean_vl, std_vl = nms(mats["val_loss"])
    fig_lv, ax = plt.subplots(figsize=(8, 5))
    for fi in range(n_f):
        ax.plot(epochs_grid, mats["train_loss"][fi], color="C0", alpha=0.2, lw=1)
        ax.plot(epochs_grid, mats["val_loss"][fi], color="C1", alpha=0.2, lw=1)
    ax.plot(epochs_grid, mean_tr, color="C0", lw=2, label="Mean train loss")
    ax.fill_between(epochs_grid, mean_tr - std_tr, mean_tr + std_tr, color="C0", alpha=0.12)
    ax.plot(epochs_grid, mean_vl, color="C1", lw=2, label="Mean val loss")
    ax.fill_between(epochs_grid, mean_vl - std_vl, mean_vl + std_vl, color="C1", alpha=0.12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy (class-weighted)")
    ax.set_title("Training vs validation loss (CV folds faded; mean ± std)")
    ax.legend()
    fig_lv.tight_layout()
    fig_lv.savefig(FIG / "10_train_val_loss.png", dpi=150)
    plt.close(fig_lv)

    df = pd.DataFrame([metrics_row])
    df.to_csv(ART / "test_metrics_table.csv", index=False)
    df.to_csv(FIG / "test_metrics_table.csv", index=False)

    col_order = [
        "split_seed",
        "threshold",
        "test_loss",
        "accuracy",
        "auc_roc",
        "average_precision",
        "precision_m",
        "recall_m",
        "sensitivity",
        "specificity",
        "npv",
        "f1_m",
        "f2_m",
        "f1_b",
        "macro_f1",
    ]
    rows = []
    for k in col_order:
        v = metrics_row[k]
        if k == "split_seed":
            rows.append([k, str(int(v))])
        else:
            rows.append([k, f"{float(v):.6f}"])
    fig_tbl, ax_tbl = plt.subplots(figsize=(10, 6))
    ax_tbl.axis("off")
    tbl = ax_tbl.table(
        cellText=rows,
        colLabels=["Metric", "Value"],
        loc="center",
        cellLoc="left",
        colWidths=[0.45, 0.45],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.05, 1.35)
    ax_tbl.set_title("Held-out test — ensemble @ τ from development OOF")
    fig_tbl.tight_layout()
    fig_tbl.savefig(FIG / "12_test_metrics_table.png", dpi=150, bbox_inches="tight")
    plt.close(fig_tbl)

    print(
        "Updated",
        FIG / "09_auc_roc_test_only.png",
        FIG / "10_train_val_loss.png",
        FIG / "12_test_metrics_table.png",
        FIG / "test_metrics_table.csv",
    )


if __name__ == "__main__":
    main()
