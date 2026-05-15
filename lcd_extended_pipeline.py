"""
Full LCDD training + extended reporting (figures, metrics table, Grad-CAM, saved artifacts).

Executes the same setup as `01LCDD_Model_Design.ipynb` (cells 0–7, 9–10), then runs CV
training with validation loss logged, held-out test evaluation, artifact export, and figures.

Usage (from project root, with venv activated):
  python lcd_extended_pipeline.py

Outputs under `run_artifacts/` and `figures_report/` (see main()).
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parent
NB_PATH = ROOT / "01LCDD_Model_Design.ipynb"
ARTIFACT_DIR = ROOT / "run_artifacts"
FIGURES_DIR = ROOT / "figures_report"


def _exec_nb_cells(glb: dict, indices: list[int]) -> None:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    for i in indices:
        cell = nb["cells"][i]
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        exec(compile(src, f"notebook_cell_{i}", "exec"), glb, glb)


@torch.no_grad()
def _mean_weighted_ce(model, loader, device, criterion) -> float:
    model.eval()
    tot, n = 0.0, 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        tot += float(loss.item()) * labels.size(0)
        n += int(labels.size(0))
    return tot / max(n, 1)


def _run_cv_with_val_loss(glb: dict) -> None:
    """Mirror notebook CV cell but append `val_loss` each epoch (same weighted CE as training)."""
    device = glb["device"]
    hparams = glb["hparams"]
    seed = int(hparams["seed"])
    n_folds = int(hparams["n_folds"])
    epochs = int(hparams["epochs"])
    patience = int(hparams["patience"])
    min_delta = float(hparams["min_delta"])
    batch_size = int(hparams["batch_size"])
    weights_ckpt = hparams.get("checkpoint_metric_weights", glb["DEFAULT_HPARAMS"]["checkpoint_metric_weights"])

    LungCancerDataset = glb["LungCancerDataset"]
    LungCNN = glb["LungCNN"]
    annotations_df = glb["annotations_df"]
    luna_root = glb["luna_root"]
    train_transform = glb["train_transform"]
    val_transform = glb["val_transform"]
    indices_for_series_subset = glb["indices_for_series_subset"]
    cv_fold_train_series = glb["cv_fold_train_series"]
    cv_fold_val_series = glb["cv_fold_val_series"]
    dev_row_indices = glb["dev_row_indices"]
    base_dataset = glb["base_dataset"]
    idx_map = glb["idx_map"]
    clinical_metrics_from_probs = glb["clinical_metrics_from_probs"]
    composite_checkpoint_score = glb["composite_checkpoint_score"]
    collect_probs = glb["collect_probs"]
    train_jitter_kwargs = glb["train_jitter_kwargs"]

    oof_probs = np.full(len(dev_row_indices), np.nan, dtype=np.float64)
    oof_labels = np.array(
        base_dataset.annotations_df.iloc[dev_row_indices]["label"].astype(int).values,
        dtype=np.int32,
    )

    glb["fold_model_states"].clear()
    glb["cv_fold_histories"].clear()

    gen_master = torch.Generator().manual_seed(seed)

    for fold, (fold_train_series, fold_val_series) in enumerate(zip(cv_fold_train_series, cv_fold_val_series)):
        print(f"\n=== CV fold {fold + 1}/{n_folds} ===")
        tr_idx = indices_for_series_subset(fold_train_series)
        va_idx = indices_for_series_subset(fold_val_series)

        train_ds = Subset(
            LungCancerDataset(
                luna_root,
                annotations_df,
                transform=train_transform,
                patch_size=glb["patch_size"],
                malignancy_col="malignancy",
                **train_jitter_kwargs(),
            ),
            tr_idx,
        )
        val_ds = Subset(
            LungCancerDataset(
                luna_root,
                annotations_df,
                transform=val_transform,
                patch_size=glb["patch_size"],
                malignancy_col="malignancy",
            ),
            va_idx,
        )

        train_labels = train_ds.dataset.annotations_df.iloc[train_ds.indices]["label"].astype(int).values
        class_counts = np.bincount(train_labels, minlength=2).astype(np.float32)
        base_weights = class_counts.sum() / (2.0 * np.maximum(class_counts, 1.0))
        class_weights = base_weights.copy()
        class_weights[1] *= float(hparams["malignant_weight_boost"])
        class_weights_t = torch.tensor(class_weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights_t)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen_master)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        print("Train patches:", len(train_ds), "val patches:", len(val_ds))
        print("Train class counts:", class_counts.astype(int).tolist())

        model = LungCNN().to(device)
        wd = float(hparams.get("weight_decay", 0.0))
        optimizer = torch.optim.Adam(model.parameters(), lr=float(hparams["lr"]), weight_decay=wd)
        sch_name = str(hparams.get("lr_scheduler", "cosine")).lower()
        lr_scheduler = None
        if sch_name == "cosine":
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=int(epochs),
                eta_min=float(hparams.get("lr_min", 1e-6)),
            )

        best_score = float("-inf")
        best_state = None
        patience_counter = 0
        hist_rows = []

        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            running_correct = 0
            running_total = 0
            train_bar = tqdm(train_loader, desc=f"Fold {fold+1} Ep {epoch+1}/{epochs} [train]", leave=False)
            for images, labels in train_bar:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                running_correct += (predicted == labels).sum().item()
                running_total += labels.size(0)

            train_loss = running_loss / max(len(train_loader), 1)
            train_acc = 100.0 * running_correct / max(running_total, 1)

            val_loss = _mean_weighted_ce(model, val_loader, device, criterion)
            val_probs_epoch, val_y_epoch = collect_probs(model, val_loader)
            cm = clinical_metrics_from_probs(val_y_epoch, val_probs_epoch)
            ck_score = composite_checkpoint_score(cm, weights_ckpt)

            row = {"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, **cm}
            hist_rows.append(row)

            print(
                f"Ep {epoch+1}/{epochs}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} train_acc={train_acc:.2f}% | "
                f"lr={optimizer.param_groups[0]['lr']:.3e} | "
                f"val_auc={cm['auc']:.4f} val_AP={cm['average_precision']:.4f} τ={cm['thr_tune']:.3f} "
                f"bal_acc={cm['balanced_accuracy']:.4f} sens={cm['sensitivity']:.4f} spec={cm['specificity']:.4f} npv={cm['npv']:.4f} | "
                f"composite={ck_score:.4f}"
            )

            if ck_score > best_score + min_delta:
                best_score = ck_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping fold {fold+1} at epoch {epoch+1}. Best composite={best_score:.5f}")
                    break

            if lr_scheduler is not None:
                lr_scheduler.step()

        if best_state is None:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        glb["fold_model_states"].append(best_state)
        glb["cv_fold_histories"].append(hist_rows)

        model.load_state_dict(best_state)
        val_probs_best, _ = collect_probs(model, val_loader)
        for gi, pr in zip(va_idx, val_probs_best):
            oof_probs[idx_map[int(gi)]] = pr

    print("\nOOF coverage:", float(np.isfinite(oof_probs).mean()))
    oof_global_metrics = clinical_metrics_from_probs(oof_labels, oof_probs)
    glb["oof_global_metrics"] = oof_global_metrics
    glb["oof_thr"] = float(oof_global_metrics["thr_tune"])
    glb["oof_probs"] = oof_probs
    glb["oof_labels"] = oof_labels

    print("\n=== Discrimination (threshold-free) — pooled development OOF scores ===")
    print(f"  Primary   AUC-ROC: {oof_global_metrics['auc']:.6f}")
    print(f"  Secondary average precision (PR-AUC): {oof_global_metrics['average_precision']:.6f}")
    print("\nChosen τ (development OOF):", round(glb["oof_thr"], 6))


@torch.no_grad()
def _collect_logits_for_loader(model, loader, device):
    parts = []
    ys = []
    model.eval()
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        parts.append(logits.detach().cpu().numpy())
        ys.append(labels.numpy())
    return np.concatenate(parts, axis=0), np.concatenate(ys).astype(np.int32)


def _test_ensemble_logits(glb) -> tuple[np.ndarray, np.ndarray]:
    """Average logits across fold checkpoints; return mean_logits (N,2), y_true."""
    device = glb["device"]
    test_loader = DataLoader(glb["test_dataset"], batch_size=int(glb["hparams"]["batch_size"]), shuffle=False)
    n_folds = len(glb["fold_model_states"])
    acc = None
    model = glb["LungCNN"]().to(device)
    ys = None
    for state in tqdm(glb["fold_model_states"], desc="test ensemble logits"):
        model.load_state_dict(state)
        lg, y = _collect_logits_for_loader(model, test_loader, device)
        ys = y
        acc = lg if acc is None else acc + lg
    assert acc is not None and ys is not None
    mean_logits = acc / float(n_folds)
    return mean_logits, ys


def _compute_test_metrics_row(
    split_seed: int,
    threshold: float,
    y_true: np.ndarray,
    p_malignant: np.ndarray,
) -> dict:
    y_true = np.asarray(y_true).astype(np.int32)
    p = np.asarray(p_malignant).astype(np.float64)
    y_pred = (p >= float(threshold)).astype(np.int32)

    prob = np.stack([1.0 - p, p], axis=1).clip(1e-12, 1.0 - 1e-12)
    prob /= prob.sum(axis=1, keepdims=True)
    test_loss = float(log_loss(y_true, prob, labels=[0, 1]))

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    npv = tn / max(tn + fn, 1)

    acc = float(accuracy_score(y_true, y_pred))
    auc = float(roc_auc_score(y_true, p))
    ap = float(average_precision_score(y_true, p))

    precision_m = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall_m = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_m = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    f2_m = float(fbeta_score(y_true, y_pred, beta=2.0, pos_label=1, zero_division=0))
    f1_b = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return {
        "split_seed": split_seed,
        "threshold": float(threshold),
        "test_loss": test_loss,
        "accuracy": acc,
        "auc_roc": auc,
        "average_precision": ap,
        "precision_m": precision_m,
        "recall_m": recall_m,
        "sensitivity": float(sens),
        "specificity": float(spec),
        "npv": float(npv),
        "f1_m": f1_m,
        "f2_m": f2_m,
        "f1_b": f1_b,
        "macro_f1": macro_f1,
    }


def _hist_to_matrices(histories: list[list[dict]], keys: list[str]):
    max_ep = max(len(h) for h in histories)
    n_f = len(histories)
    mats = {k: np.full((n_f, max_ep), np.nan, dtype=np.float64) for k in keys}
    epochs = np.arange(1, max_ep + 1)
    for fi, hist in enumerate(histories):
        for row in hist:
            ep = int(row["epoch"]) - 1
            for k in keys:
                if k in row:
                    mats[k][fi, ep] = float(row[k])
    return epochs, mats


def _nan_mean_std(mat: np.ndarray):
    return np.nanmean(mat, axis=0), np.nanstd(mat, axis=0)


class _NumpyJSONEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def _save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, cls=_NumpyJSONEncoder), encoding="utf-8")


def _grad_cam_malignant(model: nn.Module, input_tensor: torch.Tensor, device) -> np.ndarray:
    """Grad-CAM (class 1) w.r.t. conv3 pre-pool activations. input_tensor: (1,1,224,224)."""
    model.eval()
    activations = []

    def fwd_hook(_m, _inp, out):
        out.retain_grad()
        activations.append(out)

    h = model.conv3.register_forward_hook(fwd_hook)
    try:
        input_tensor = input_tensor.to(device)
        logits = model(input_tensor)
        score = logits[:, 1].sum()
        model.zero_grad(set_to_none=True)
        score.backward(retain_graph=False)
    finally:
        h.remove()

    act = activations[0]
    grad = act.grad
    if grad is None:
        raise RuntimeError("Grad-CAM: no gradient on conv3 activations.")

    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1, keepdim=False).squeeze(0)
    cam = F.relu(cam)
    cam = cam.detach().cpu().numpy()
    cmin, cmax = cam.min(), cam.max()
    if cmax > cmin:
        cam = (cam - cmin) / (cmax - cmin)
    return cam


def _overlay_cam_on_gray(img224: np.ndarray, cam_small: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    """img224 float [0,1] (224,224); cam_small 2D, upsampled inside."""
    t = torch.from_numpy(cam_small.astype(np.float32))[None, None, ...]
    up = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False).squeeze().numpy()
    cmap = plt.get_cmap("jet")
    heat = cmap(up)[..., :3]
    base = np.stack([img224, img224, img224], axis=-1)
    return (1 - alpha) * base + alpha * heat


def main() -> None:
    os.chdir(ROOT)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    glb: dict = {"__name__": "__main__"}
    # Notebook cells: imports, data, sanity/viz/preprocess/dataset/split, CNN, metrics helpers
    _exec_nb_cells(glb, [0, 1, 2, 3, 4, 5, 6, 7, 9, 10])

    _run_cv_with_val_loss(glb)

    _save_json(ARTIFACT_DIR / "oof_global_metrics.json", glb["oof_global_metrics"])

    mean_logits, test_targets = _test_ensemble_logits(glb)
    p_test = torch.softmax(torch.from_numpy(mean_logits), dim=1).numpy()[:, 1]

    thr = float(glb["oof_thr"])
    metrics_row = _compute_test_metrics_row(int(glb["hparams"]["seed"]), thr, test_targets, p_test)
    df_metrics = pd.DataFrame([metrics_row])
    csv_path = ARTIFACT_DIR / "test_metrics_table.csv"
    df_metrics.to_csv(csv_path, index=False)
    df_metrics.to_csv(FIGURES_DIR / "test_metrics_table.csv", index=False)
    _save_json(ARTIFACT_DIR / "test_metrics_table.json", metrics_row)

    # --- Figure: metrics as a readable table (same columns as CSV)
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
        rows.append([k, f"{float(v):.6f}" if k != "split_seed" else str(int(v))])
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
    fig_tbl.savefig(FIGURES_DIR / "12_test_metrics_table.png", dpi=150, bbox_inches="tight")
    plt.close(fig_tbl)

    # Raw arrays for later replotting
    np.savez_compressed(
        ARTIFACT_DIR / "scores.npz",
        test_targets=test_targets,
        test_probs_malignant=p_test,
        test_logits=mean_logits.astype(np.float32),
        oof_labels=glb["oof_labels"],
        oof_probs=glb["oof_probs"],
        oof_thr=np.float32(thr),
    )

    _save_json(ARTIFACT_DIR / "cv_fold_histories.json", glb["cv_fold_histories"])
    _save_json(ARTIFACT_DIR / "hparams.json", glb["hparams"])
    torch.save(glb["fold_model_states"], ARTIFACT_DIR / "fold_model_states.pt")

    # --- Figure: AUC-ROC only (test)
    fpr, tpr, _ = roc_curve(test_targets, p_test)
    fig_roc, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {metrics_row['auc_roc']:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.35)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Held-out test — ROC (ensemble mean logits)")
    ax.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(FIGURES_DIR / "09_auc_roc_test_only.png", dpi=150)
    plt.close(fig_roc)

    # --- Figure: train / val loss
    keys_tl = ["train_loss", "val_loss"]
    epochs_grid, mats = _hist_to_matrices(glb["cv_fold_histories"], keys_tl)
    mean_tr, std_tr = _nan_mean_std(mats["train_loss"])
    mean_vl, std_vl = _nan_mean_std(mats["val_loss"])

    fig_lv, ax = plt.subplots(figsize=(8, 5))
    for fi in range(mats["train_loss"].shape[0]):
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
    fig_lv.savefig(FIGURES_DIR / "10_train_val_loss.png", dpi=150)
    plt.close(fig_lv)

    # --- Grad-CAM: pick two correct test patches
    y_pred = (p_test >= thr).astype(np.int32)
    idx_bb_candidates = np.where((y_pred == 0) & (test_targets == 0))[0]
    idx_mm_candidates = np.where((y_pred == 1) & (test_targets == 1))[0]
    if len(idx_bb_candidates) == 0 or len(idx_mm_candidates) == 0:
        raise RuntimeError("Could not find a correct benign and/or malignant test patch for Grad-CAM.")
    idx_bb = int(idx_bb_candidates[0])
    idx_mm = int(idx_mm_candidates[0])

    device = glb["device"]
    model = glb["LungCNN"]().to(device)
    model.load_state_dict(glb["fold_model_states"][0])

    def _tensor_for_cam(local_idx: int) -> tuple[torch.Tensor, np.ndarray, str]:
        img, lab = glb["test_dataset"][local_idx]
        if img.dim() == 3:
            batch = img.unsqueeze(0)
        else:
            batch = img
        gray = (batch[0, 0].detach().cpu().numpy() * 0.5 + 0.5).clip(0.0, 1.0)
        tag = "pred_benign_true_benign" if int(lab) == 0 else "pred_malignant_true_malignant"
        return batch, gray, tag

    for local_idx, name in [(idx_bb, "gradcam_true_benign"), (idx_mm, "gradcam_true_malignant")]:
        batch, gray, _tag = _tensor_for_cam(local_idx)
        cam = _grad_cam_malignant(model, batch, device)
        overlay = _overlay_cam_on_gray(gray, cam)
        fig_c, axc = plt.subplots(1, 3, figsize=(12, 4))
        axc[0].imshow(gray, cmap="gray", vmin=0, vmax=1)
        axc[0].set_title("Patch (gray)")
        axc[0].axis("off")
        up = F.interpolate(
            torch.from_numpy(cam.astype(np.float32))[None, None, ...],
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        ).squeeze()
        axc[1].imshow(up.numpy(), cmap="jet")
        axc[1].set_title("Grad-CAM (malignant class)")
        axc[1].axis("off")
        axc[2].imshow(np.clip(overlay, 0, 1))
        prob = float(p_test[local_idx])
        axc[2].set_title(f"Overlay  p(malignant)={prob:.3f}  τ={thr:.3f}")
        axc[2].axis("off")
        fig_c.suptitle(name.replace("_", " ").title())
        fig_c.tight_layout()
        fig_c.savefig(FIGURES_DIR / f"11_{name}.png", dpi=150)
        plt.close(fig_c)

    _save_json(
        ARTIFACT_DIR / "gradcam_indices.json",
        {"idx_test_pred_benign_true_benign": idx_bb, "idx_test_pred_malignant_true_malignant": idx_mm},
    )

    print("\nSaved:")
    print(" ", csv_path)
    print(" ", ARTIFACT_DIR / "scores.npz")
    print(" ", ARTIFACT_DIR / "fold_model_states.pt")
    print(" ", FIGURES_DIR / "09_auc_roc_test_only.png")
    print(" ", FIGURES_DIR / "10_train_val_loss.png")
    print(" ", FIGURES_DIR / "11_gradcam_true_benign.png")
    print(" ", FIGURES_DIR / "11_gradcam_true_malignant.png")
    print(" ", FIGURES_DIR / "12_test_metrics_table.png")
    print(" ", FIGURES_DIR / "test_metrics_table.csv")


if __name__ == "__main__":
    main()
