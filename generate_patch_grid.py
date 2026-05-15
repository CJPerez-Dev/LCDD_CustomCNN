#!/usr/bin/env python3
"""
Build a plain image grid (no titles or class labels) of LUNA16 axial CT patches.

Defaults: 3 rows x 5 columns, roughly balanced benign vs malignant samples.

Requires: pandas, numpy, Pillow, SimpleITK.
Optional: kagglehub (same auto-download flow as the notebook).
"""

from __future__ import annotations

import argparse
import os
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

try:
    import SimpleITK as sitk
except ImportError as e:
    raise SystemExit("Install SimpleITK: pip install SimpleITK") from e


def _luna_annotations_has_coords(csv_path: str) -> bool:
    try:
        header_cols = set(pd.read_csv(csv_path, nrows=0).columns)
    except Exception:
        return False
    return {"seriesuid", "coordX", "coordY", "coordZ"}.issubset(header_cols)


def resolve_luna_root(args: argparse.Namespace) -> tuple[str, str]:
    """Return (luna_root, annotations_csv)."""
    if args.annotations_csv:
        ann = os.path.abspath(args.annotations_csv)
        if not os.path.isfile(ann):
            raise FileNotFoundError(ann)
        root = os.path.abspath(args.luna_root) if args.luna_root else str(Path(ann).resolve().parent)
        return root, ann

    if args.luna_root:
        root = os.path.abspath(args.luna_root)
        ann = os.path.join(root, "annotations.csv")
        if not os.path.isfile(ann):
            raise FileNotFoundError(f"Missing annotations.csv under {root}")
        return root, ann

    env_root = os.environ.get("LUNA16_ROOT")
    if env_root:
        root = os.path.abspath(env_root)
        ann = os.path.join(root, "annotations.csv")
        if os.path.isfile(ann) and _luna_annotations_has_coords(ann):
            return root, ann

    luna_root = "/content/luna16"
    annotations_csv = os.path.join(luna_root, "annotations.csv")

    if os.path.isfile(annotations_csv) and _luna_annotations_has_coords(annotations_csv):
        return luna_root, annotations_csv

    try:
        import kagglehub
        from pathlib import Path as P

        for slug in ["avc0706/luna16", "fanbyprinciple/luna-lung-cancer-dataset"]:
            try:
                download_root = kagglehub.dataset_download(slug)
                ann_path = next(P(download_root).rglob("annotations.csv"), None)
                if ann_path is not None and _luna_annotations_has_coords(str(ann_path)):
                    return str(download_root), str(ann_path)
            except Exception:
                continue
    except ImportError:
        pass

    raise FileNotFoundError(
        "Could not locate LUNA16. Pass --luna-root and/or --annotations-csv, "
        "or set LUNA16_ROOT to the dataset folder containing subset*/**.mhd."
    )


def ensure_malignancy_csv(project_root: Path) -> Path:
    path = project_root / "lidc_malignancy_mapping.csv"
    if path.exists():
        return path
    gist_url = (
        "https://gist.githubusercontent.com/CJPerez-Dev/2413681d623b40050f93ded2c888dee5/"
        "raw/bda4a9c694d0236f9bab5738b94ba96885dd9e13/lidc_malignancy_mapping.csv"
    )
    print(f"Downloading malignancy mapping CSV -> {path}")
    urllib.request.urlretrieve(gist_url, str(path))
    return path


def build_labeled_annotations(annotations_csv: str, project_root: Path) -> pd.DataFrame:
    annotations_df = pd.read_csv(annotations_csv)
    required = {"seriesuid", "coordX", "coordY", "coordZ"}
    missing = required - set(annotations_df.columns)
    if missing:
        raise ValueError(f"annotations.csv missing columns {sorted(missing)}")

    mal_path = ensure_malignancy_csv(project_root)
    mal_df = pd.read_csv(str(mal_path))
    mal_cols = [c for c in mal_df.columns if "malig" in c.lower()]
    if not mal_cols:
        raise ValueError(f"No malignancy column in {mal_path}")
    malignancy_score_col = mal_cols[0]
    coord_cols = ["coordX", "coordY", "coordZ"]
    if not set(coord_cols).issubset(set(mal_df.columns)):
        col_map = {c.lower(): c for c in mal_df.columns}
        cx, cy, cz = col_map.get("coordx"), col_map.get("coordy"), col_map.get("coordz")
        if cx is None or cy is None or cz is None:
            raise ValueError("Mapping CSV needs coordX/coordY/coordZ")
        mal_df = mal_df.rename(columns={cx: "coordX", cy: "coordY", cz: "coordZ"})
    if malignancy_score_col != "malignancy":
        mal_df = mal_df.rename(columns={malignancy_score_col: "malignancy"})
    if "seriesuid" not in mal_df.columns:
        raise ValueError("Mapping CSV needs seriesuid")

    LUNA_ROUND = 2
    annotations_df = annotations_df.copy()
    annotations_df["coordX_r"] = annotations_df["coordX"].round(LUNA_ROUND)
    annotations_df["coordY_r"] = annotations_df["coordY"].round(LUNA_ROUND)
    annotations_df["coordZ_r"] = annotations_df["coordZ"].round(LUNA_ROUND)
    mal_df = mal_df.copy()
    mal_df["coordX_r"] = mal_df["coordX"].round(LUNA_ROUND)
    mal_df["coordY_r"] = mal_df["coordY"].round(LUNA_ROUND)
    mal_df["coordZ_r"] = mal_df["coordZ"].round(LUNA_ROUND)

    merged = annotations_df.merge(
        mal_df[["seriesuid", "coordX_r", "coordY_r", "coordZ_r", "malignancy"]],
        on=["seriesuid", "coordX_r", "coordY_r", "coordZ_r"],
        how="inner",
    )
    merged["label"] = merged["malignancy"].apply(
        lambda s: 0 if int(s) in (1, 2) else (1 if int(s) in (4, 5) else np.nan)
    )
    out = merged.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)
    return out


class LunaPatchExtractor:
    """Extract windowed axial patches matching `LungCancerDataset` in the notebook."""

    def __init__(
        self,
        luna_root: str,
        annotations_df: pd.DataFrame,
        patch_size: int = 224,
        window_center: float = -600.0,
        window_width: float = 1500.0,
        coords_in_mm: bool = True,
        malignancy_col: str = "malignancy",
    ):
        self.luna_root = luna_root
        self.annotations_df = annotations_df.reset_index(drop=True)
        self.patch_size = int(patch_size)
        self.window_center = float(window_center)
        self.window_width = float(window_width)
        self.coords_in_mm = bool(coords_in_mm)
        self.malignancy_col = malignancy_col

        subset_re = re.compile(r"subset\d+")
        self.series_to_mhd: dict[str, str] = {}
        for root_dir, _, files in os.walk(self.luna_root):
            root_l = root_dir.lower()
            if "seg-lungs" in root_l:
                continue
            if subset_re.search(root_l) is None:
                continue
            for fn in files:
                if fn.lower().endswith(".mhd"):
                    seriesuid = fn[:-4]
                    self.series_to_mhd[str(seriesuid)] = os.path.join(root_dir, fn)

        seriesuids = set(self.annotations_df["seriesuid"].astype(str).tolist())
        valid = seriesuids & set(self.series_to_mhd.keys())
        if not valid:
            raise FileNotFoundError("No CT .mhd volumes found under subset0..subset4 for annotations.")

        self.annotations_df = self.annotations_df[
            self.annotations_df["seriesuid"].astype(str).isin(valid)
        ].reset_index(drop=True)

        self._cache_seriesuid: str | None = None
        self._cache_volume: np.ndarray | None = None
        self._cache_spacing = None
        self._cache_origin = None

    def __len__(self):
        return len(self.annotations_df)

    def _load_volume(self, seriesuid: str):
        mhd_path = self.series_to_mhd[str(seriesuid)]
        img = sitk.ReadImage(mhd_path)
        volume = sitk.GetArrayFromImage(img).astype(np.float32)
        self._cache_seriesuid = str(seriesuid)
        self._cache_volume = volume
        self._cache_spacing = img.GetSpacing()
        self._cache_origin = img.GetOrigin()

    def _coords_to_voxel(self, coordX, coordY, coordZ):
        if self.coords_in_mm:
            ox, oy, oz = self._cache_origin
            sx, sy, sz = self._cache_spacing
            x = int(round((float(coordX) - ox) / sx))
            y = int(round((float(coordY) - oy) / sy))
            z = int(round((float(coordZ) - oz) / sz))
        else:
            x = int(round(float(coordX)))
            y = int(round(float(coordY)))
            z = int(round(float(coordZ)))
        return x, y, z

    def _crop_with_padding(self, slice2d, x_idx: int, y_idx: int):
        H, W = slice2d.shape
        p = self.patch_size
        half = p // 2
        x0 = x_idx - half
        y0 = y_idx - half
        x1 = x0 + p
        y1 = y0 + p
        patch = np.zeros((p, p), dtype=np.float32)
        src_x0 = max(x0, 0)
        src_y0 = max(y0, 0)
        src_x1 = min(x1, W)
        src_y1 = min(y1, H)
        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        if src_x1 > src_x0 and src_y1 > src_y0:
            patch[dst_y0:dst_y1, dst_x0:dst_x1] = slice2d[src_y0:src_y1, src_x0:src_x1]
        return patch

    def patch_u8(self, idx: int) -> np.ndarray:
        row = self.annotations_df.iloc[idx]
        seriesuid = str(row["seriesuid"])
        if self._cache_seriesuid != seriesuid:
            self._load_volume(seriesuid)

        volume = self._cache_volume
        x_idx, y_idx, z_idx = self._coords_to_voxel(row["coordX"], row["coordY"], row["coordZ"])
        z_idx = max(0, min(int(round(z_idx)), volume.shape[0] - 1))
        x_idx = max(0, min(int(round(x_idx)), volume.shape[2] - 1))
        y_idx = max(0, min(int(round(y_idx)), volume.shape[1] - 1))

        slice2d = volume[z_idx]
        patch = self._crop_with_padding(slice2d, x_idx, y_idx)

        lower = self.window_center - self.window_width / 2.0
        upper = self.window_center + self.window_width / 2.0
        patch = np.clip(patch, lower, upper)
        patch = (patch - lower) / max(upper - lower, 1e-6)
        return (patch * 255.0).astype(np.uint8)


def mixed_indices(labels: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    labels = np.asarray(labels)
    benign = np.where(labels == 0)[0]
    mal = np.where(labels == 1)[0]
    rng.shuffle(benign)
    rng.shuffle(mal)
    half = n // 2
    nb = min(half, len(benign))
    nm = min(n - nb, len(mal))
    out = np.concatenate([benign[:nb], mal[:nm]])
    if len(out) < n:
        pool = np.setdiff1d(np.concatenate([benign, mal]), out)
        rng.shuffle(pool)
        need = n - len(out)
        out = np.concatenate([out, pool[:need]])
    rng.shuffle(out)
    return out[:n]


def save_grid(patches: list[np.ndarray], rows: int, cols: int, out_path: Path) -> None:
    if len(patches) != rows * cols:
        raise ValueError(f"Expected {rows * cols} patches, got {len(patches)}")
    h, w = patches[0].shape[:2]
    grid = Image.new("L", (cols * w, rows * h))
    for i, arr in enumerate(patches):
        r, c = divmod(i, cols)
        grid.paste(Image.fromarray(arr, mode="L"), (c * w, r * h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    print(f"Wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="LUNA16 patch montage (no labels).")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--cols", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path(__file__).resolve().parent / "patch_grid.png"),
    )
    parser.add_argument("--luna-root", type=str, default=None, help="LUNA16 root (subset folders).")
    parser.add_argument("--annotations-csv", type=str, default=None)
    parser.add_argument("--patch-size", type=int, default=224)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    rng = np.random.default_rng(args.seed)

    luna_root, annotations_csv = resolve_luna_root(args)
    ann_df = build_labeled_annotations(annotations_csv, project_root)

    extractor = LunaPatchExtractor(luna_root, ann_df, patch_size=args.patch_size)
    labels = extractor.annotations_df["label"].astype(int).values

    n = args.rows * args.cols
    idxs = mixed_indices(labels, n, rng)
    patches = [extractor.patch_u8(int(i)) for i in idxs]

    save_grid(patches, args.rows, args.cols, Path(args.out))


if __name__ == "__main__":
    main()
