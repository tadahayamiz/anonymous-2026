# -*- coding: utf-8 -*-
# src/path_ssl_stability/data.py
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List, Any

import numpy as np
from pathlib import Path

import torch

from torch.utils.data import DataLoader, Subset, Dataset

# torchvision is optional for toy tests / lightweight environments.
try:
    from torchvision import transforms as T  # type: ignore
    from torchvision.datasets import ImageFolder  # type: ignore
except Exception:  # pragma: no cover
    T = None  # type: ignore
    ImageFolder = None  # type: ignore

from ..utils import ensure_dir, save_json


def _seed_worker(worker_id: int) -> None:
    """Deterministic seeding for DataLoader workers.

    PyTorch assigns each worker a base seed derived from the DataLoader generator.
    We propagate that seed to Python's random and NumPy to avoid silent drift.
    """

    base_seed = int(torch.initial_seed())  # includes worker_id offset
    np.random.seed(base_seed % (2**32 - 1))
    random.seed(base_seed)


def _make_torch_generator(seed: int):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


# -----------------------------
# aug presets (unchanged)
# -----------------------------
@dataclass(frozen=True)
class AugmentPreset:
    img_size: int = 96

    # NOTE: Keep the default close to the original BT-style recipe used in legacy BT experiments
    # (moderate color jitter, no solarization; blur optional).
    def bt(self, *, color_jitter_strength: float = 0.2, gaussian_blur: bool = False) -> T.Compose:
        """Barlow Twins-style two-crop augmentation.

        This preset is intentionally kept compatible with the historical BT
        experiments in this repository (exp01/exp10): moderate color jitter and
        optional Gaussian blur.
        """
        if T is None:
            raise ImportError("AugmentPreset requires torchvision. Please install torchvision.")
        s = float(color_jitter_strength)
        ops = [
            T.RandomResizedCrop(self.img_size, scale=(0.4, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=s, contrast=s, saturation=s, hue=0.02),
        ]
        if bool(gaussian_blur):
            ops.append(T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)))
        ops.append(T.ToTensor())
        return T.Compose(ops)

    def weak(self) -> T.Compose:
        if T is None:
            raise ImportError("AugmentPreset requires torchvision. Please install torchvision.")
        return T.Compose([
            T.RandomResizedCrop(self.img_size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            T.ToTensor(),
        ])

    def strong(self) -> T.Compose:
        if T is None:
            raise ImportError("AugmentPreset requires torchvision. Please install torchvision.")
        return T.Compose([
            T.RandomResizedCrop(self.img_size, scale=(0.4, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
            T.RandomGrayscale(p=0.2),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            T.ToTensor(),
        ])


class TwoCropTransform:
    """Return two augmented views for BT/SimCLR-like SSL."""
    def __init__(self, base_transform):
        self.t = base_transform

    def __call__(self, x):
        return self.t(x), self.t(x)


class ToyPatchDataset(Dataset):
    """Small deterministic dataset for unit tests (no files required)."""

    def __init__(self, *, length: int = 32, img_size: int = 96, seed: int = 0, transform=None):
        super().__init__()
        self.length = int(length)
        self.img_size = int(img_size)
        self.seed = int(seed)
        self.transform = transform

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        # Deterministic per-index random image
        import torch

        g = torch.Generator()
        g.manual_seed(self.seed * 100000 + int(idx))
        x = torch.rand(3, self.img_size, self.img_size, generator=g)
        y = int(idx % 2)
        if self.transform is not None:
            x = self.transform(x)
        return x, y


# -----------------------------
# dataset specs
# -----------------------------
@dataclass(frozen=True)
class FolderDatasetPaths:
    """
    ImageFolder layout:
      data_root/
        train/0/*.png ...
        val/0/*.png ...
        test/0/*.png ...
    """
    data_root: str
    split: str = "train"

    def dirpath(self) -> str:
        return os.path.join(self.data_root, self.split)


@dataclass(frozen=True)
class DatasetSpec:
    """
    A unified dataset spec for patch datasets.

    kind:
      - "imagefolder": ImageFolder(root=data_root/split)
      - "pcam_h5": torchvision.datasets.PCAM(root=data_root, split=split)  # expects H5 under root/pcam/*.h5
      - "h5": generic H5 dataset with datasets "images" and "labels"
              (and optionally split-specific files)

    For "h5":
      - If h5_path_template is given, it can include "{split}" placeholder.
        e.g. "/content/work/myset/{split}.h5"
      - Or h5_path can be a single file containing all splits and you pass split_indices
        (not implemented here to keep simple; prefer per-split h5 files).
    """
    kind: str
    data_root: str
    # generic h5 support
    h5_path_template: Optional[str] = None
    images_key: str = "images"
    labels_key: str = "labels"

    # h5_pair support (x/y in separate files)
    x_path_template: Optional[str] = None
    y_path_template: Optional[str] = None
    split_name_map: Optional[Dict[str, str]] = None
    x_key: Optional[str] = None
    y_key: Optional[str] = None

    # strict mode: disallow implicit fallbacks / auto-discovery
    strict: bool = False


# -----------------------------
# generic H5 dataset (patches)
# -----------------------------
class H5PatchDataset(Dataset):
    """
    Generic H5 dataset:
      - images: (N, H, W, C) uint8 OR (N, C, H, W) uint8/float
      - labels: (N,) int

    Loads lazily; opens file on first access per worker (safe for DataLoader with num_workers>0).
    """
    def __init__(
        self,
        h5_path: str,
        images_key: str = "images",
        labels_key: str = "labels",
        transform=None,
        strict: bool = False,
    ):
        self.h5_path = str(h5_path)
        self.images_key = images_key
        self.labels_key = labels_key
        self.transform = transform
        self.strict = bool(strict)

        self._h5 = None
        # Optional separate label file for torchvision PCam-style exports
        # where images and labels are stored in separate files (e.g., *_x.h5 and *_y.h5).
        self._h5_y = None
        self._images = None
        self._labels = None
        self._len = None

        # Labels are loaded lazily. Some pipelines only need dataset length (e.g., split indices)
        # so we must be able to open x.h5 and infer length without requiring labels.
        self._labels_ready = False

    def _ensure_open_images(self):
        """Open HDF5 and resolve the image dataset only."""
        if self._h5 is not None and self._images is not None and self._len is not None:
            return
        import h5py  # local import to avoid hard dependency unless used
        self._h5 = h5py.File(self.h5_path, "r")

        # images
        if self.images_key in self._h5:
            self._images = self._h5[self.images_key]
        else:
            if self.strict:
                raise KeyError(
                    f"Strict mode: images_key='{self.images_key}' not found in HDF5: {self.h5_path}. "
                    "Please set images_key explicitly or fix the export."
                )
            # fallback: choose the largest dataset with 3/4 dims
            cands: List[Tuple[int, str]] = []

            def visitor(name, obj):
                if isinstance(obj, h5py.Dataset):
                    try:
                        shape = obj.shape
                        if shape is None or len(shape) not in (3, 4):
                            return
                        n = int(shape[0])
                        if n <= 0:
                            return
                        size = int(np.prod(shape))
                        cands.append((size, name))
                    except Exception:
                        return

            self._h5.visititems(visitor)
            if not cands:
                raise RuntimeError(f"Could not find image dataset in HDF5: {self.h5_path}")
            cands.sort(reverse=True, key=lambda x: x[0])
            self._images = self._h5[cands[0][1]]

        self._len = int(self._images.shape[0])

    def _pick_label_dataset(self, h5, *, n: int):
        """Pick a label dataset from an opened H5 file.

        Accepts any dataset whose first dimension matches n. This supports:
          - (N,) class ids
          - (N,1) or (N,1,1,1) (torchvision PCam)
          - (N,C) multi-label / multi-task
        """
        import h5py

        # 1) explicit key
        if self.labels_key in h5:
            ds = h5[self.labels_key]
            if ds.shape is not None and len(ds.shape) >= 1 and int(ds.shape[0]) == n:
                return ds

        # 2) search by first dimension
        cands_lbl: List[str] = []

        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                try:
                    shape = obj.shape
                    if shape is None or len(shape) == 0:
                        return
                    if int(shape[0]) == n:
                        cands_lbl.append(name)
                except Exception:
                    return

        h5.visititems(visitor)
        if not cands_lbl:
            raise RuntimeError(
                f"Could not find label dataset in HDF5. Tried labels_key='{self.labels_key}' and datasets with first-dim length={n}."
            )

        # prefer common names
        prefer = ["labels", "y", "target", "targets"]
        for nm in prefer:
            if nm in cands_lbl:
                return h5[nm]
        return h5[cands_lbl[0]]

    def _ensure_open_labels(self):
        """Resolve labels from the same file or a paired *_y.h5 file."""
        if self._labels_ready:
            return
        self._ensure_open_images()
        import h5py
        from pathlib import Path
        import re

        n = int(self._len)

        # 1) labels in x.h5
        try:
            self._labels = self._pick_label_dataset(self._h5, n=n)
            self._labels_ready = True
            return
        except Exception:
            pass

        # 2) paired label file (torchvision PCam)
        try:
            p = Path(self.h5_path)
            y_path = None
            if re.search(r"_x\\.h5$", p.name):
                y_path = p.with_name(re.sub(r"_x\\.h5$", "_y.h5", p.name))
            if y_path is not None and y_path.exists():
                self._h5_y = h5py.File(str(y_path), "r")
                self._labels = self._pick_label_dataset(self._h5_y, n=n)
                self._labels_ready = True
                return
        except Exception:
            pass

        raise RuntimeError(
            f"Could not find label dataset in HDF5: {self.h5_path}. "
            f"Tried labels_key='{self.labels_key}' in x.h5 and also a paired label file (if present)."
        )

    def _ensure_open(self):
        # Backward-compatible: open both images and labels.
        self._ensure_open_images()
        self._ensure_open_labels()

    def __len__(self):
        if self._len is None:
            self._ensure_open_images()
        return int(self._len)

    def __getitem__(self, idx: int):
        self._ensure_open_images()
        self._ensure_open_labels()
        img = self._images[idx]
        y_raw = self._labels[idx]
        y_arr = np.asarray(y_raw)
        # PCam-style labels may be (1,1,1) etc; squeeze trailing singleton dims.
        y_arr = np.squeeze(y_arr)
        # Always return labels as a torch.Tensor (scalar or 1D+), so downstream
        # evaluation code can call .detach() consistently. Multi-label shapes
        # (e.g., (C,)) are preserved.
        import torch
        y = torch.as_tensor(y_arr, dtype=torch.long)

        # convert to PIL for torchvision transforms (expects HWC uint8 typically)
        from PIL import Image
        if isinstance(img, np.ndarray):
            if img.ndim == 3 and img.shape[-1] in (1, 3, 4):  # HWC
                pil = Image.fromarray(img.astype(np.uint8))
            elif img.ndim == 3 and img.shape[0] in (1, 3, 4):  # CHW
                pil = Image.fromarray(np.transpose(img, (1, 2, 0)).astype(np.uint8))
            else:
                raise ValueError(f"Unexpected image shape in H5: {img.shape}")
        else:
            raise ValueError("H5 images must be numpy arrays")

        if self.transform is not None:
            pil = self.transform(pil)

        return pil, y


class H5PairDataset(Dataset):
    """Generic (x.h5, y.h5) pair dataset.

    This supports datasets where images and labels are stored in separate HDF5 files.
    It is designed to be reused for multi-class datasets (e.g., NCT-CRC-HE-100K)
    as long as labels are integer-encoded.

    Notes:
      - Files are opened lazily per worker to avoid HDF5 multiprocessing issues.
      - By default, the first dataset in each H5 file is used (common in torchvision PCam).
      - You can map split names via split_name_map, e.g. {"val": "valid"}.
    """

    def __init__(
        self,
        *,
        data_root: str,
        split: str,
        x_path_template: str = "{split}_x.h5",
        y_path_template: str = "{split}_y.h5",
        split_name_map: Optional[Dict[str, str]] = None,
        x_key: Optional[str] = None,
        y_key: Optional[str] = None,
        transform=None,
        strict: bool = False,
    ):
        self.data_root = Path(data_root)
        self.split_name_map = split_name_map or {}
        self.split = self.split_name_map.get(split, split)
        self.strict = bool(strict)

        def _resolve_path(kind: str, template: str) -> Path:
            # 1) direct template
            cand = self.data_root / template.format(split=self.split)
            if cand.exists():
                return cand

            if self.strict:
                raise FileNotFoundError(
                    f"Strict mode: could not find {kind}.h5 for split='{self.split}' under {self.data_root}. "
                    f"Tried template='{template}' only (fallback glob is disabled)."
                )

            # 2) fallback glob patterns (handles torchvision PCam style names)
            suffix = "_x.h5" if kind == "x" else "_y.h5"
            patterns = [
                f"*split_{self.split}{suffix}",     # camelyonpatch_level_2_split_train_x.h5
                f"*_{self.split}{suffix}",          # ..._train_x.h5
                f"{self.split}*{suffix}",           # train_x.h5, train*_x.h5
            ]
            matches = []
            for pat in patterns:
                matches.extend(sorted(self.data_root.glob(pat)))

            # de-dup while preserving order
            uniq = []
            seen = set()
            for p in matches:
                sp = str(p)
                if sp not in seen:
                    uniq.append(p)
                    seen.add(sp)

            if len(uniq) == 1:
                return uniq[0]
            if len(uniq) == 0:
                raise FileNotFoundError(
                    f"Could not find {kind}.h5 for split='{self.split}' under {self.data_root}. "
                    f"Tried template='{template}' and fallback patterns={patterns}."
                )
            raise RuntimeError(
                f"Ambiguous {kind}.h5 for split='{self.split}' under {self.data_root}: "
                + ", ".join(str(p) for p in uniq)
                + ". Please specify x_path_template/y_path_template (or a stricter pattern)."
            )

        self.x_path = _resolve_path("x", x_path_template)
        self.y_path = _resolve_path("y", y_path_template)

        self.x_key = x_key
        self.y_key = y_key
        self.transform = transform

        self._x_h5 = None
        self._y_h5 = None
        self._x_ds = None
        self._y_ds = None
        self._len = None

    def _ensure_open(self):
        if self._x_h5 is not None:
            return
        import h5py

        self._x_h5 = h5py.File(str(self.x_path), "r")
        self._y_h5 = h5py.File(str(self.y_path), "r")

        # Choose dataset keys
        if self.x_key is None:
            if self.strict:
                raise KeyError(
                    f"Strict mode: x_key must be specified for H5PairDataset. Available keys: {list(self._x_h5.keys())}"
                )
            self.x_key = next(iter(self._x_h5.keys()))
        if self.y_key is None:
            if self.strict:
                raise KeyError(
                    f"Strict mode: y_key must be specified for H5PairDataset. Available keys: {list(self._y_h5.keys())}"
                )
            self.y_key = next(iter(self._y_h5.keys()))

        self._x_ds = self._x_h5[self.x_key]
        self._y_ds = self._y_h5[self.y_key]

        n = int(self._x_ds.shape[0])
        if int(self._y_ds.shape[0]) != n:
            raise RuntimeError(
                f"Length mismatch between x and y: x={self._x_ds.shape}, y={self._y_ds.shape}"
            )
        self._len = n

    def __len__(self) -> int:
        if self._len is None:
            self._ensure_open()
        return int(self._len)

    def __getitem__(self, idx: int):
        self._ensure_open()
        img = self._x_ds[idx]
        y = int(self._y_ds[idx])

        from PIL import Image

        if isinstance(img, np.ndarray):
            if img.ndim == 3 and img.shape[-1] in (1, 3, 4):
                pil = Image.fromarray(img.astype(np.uint8))
            elif img.ndim == 3 and img.shape[0] in (1, 3, 4):
                pil = Image.fromarray(np.transpose(img, (1, 2, 0)).astype(np.uint8))
            else:
                raise ValueError(f"Unexpected image shape in H5PairDataset: {img.shape}")
        else:
            raise ValueError("H5PairDataset images must be numpy arrays")

        if self.transform is not None:
            pil = self.transform(pil)

        return pil, y


# -----------------------------
# transforms for probe (deterministic)
# -----------------------------
def _probe_transform(img_size: int) -> T.Compose:
    return T.Compose([
        T.Resize(img_size),
        T.CenterCrop(img_size),
        T.ToTensor(),
    ])


# -----------------------------
# dataset builders
# -----------------------------
def build_dataset(
    spec: DatasetSpec,
    split: str,
    *,
    transform,
) -> Dataset:
    kind = spec.kind.lower()

    if kind == "toy":
        # Used only by pytest smoke tests.
        # data_root is ignored.
        # We vary seed per split to keep train/val/test distinct but deterministic.
        seed = 0 if split == "train" else 13 if split == "val" else 29
        # Return two identical views (no augmentation) to satisfy SSL training loops.
        def _two(x):
            return x, x
        return ToyPatchDataset(length=32, img_size=96, seed=seed, transform=_two)

    if kind == "imagefolder":
        if ImageFolder is None:
            raise ImportError("dataset_kind='imagefolder' requires torchvision. Please install torchvision.")
        return ImageFolder(root=FolderDatasetPaths(spec.data_root, split).dirpath(), transform=transform)

    if kind == "h5_pair":
        # Generic (x.h5, y.h5) pair format.
        if spec.strict:
            missing = []
            if spec.x_path_template is None:
                missing.append("x_path_template")
            if spec.y_path_template is None:
                missing.append("y_path_template")
            if spec.split_name_map is None:
                missing.append("split_name_map")
            if missing:
                raise KeyError(
                    "Strict mode: missing required dataset fields for kind='h5_pair': "
                    + ", ".join(missing)
                )
        return H5PairDataset(
            data_root=spec.data_root,
            split=split,
            x_path_template=spec.x_path_template or "{split}_x.h5",
            y_path_template=spec.y_path_template or "{split}_y.h5",
            split_name_map=spec.split_name_map,
            x_key=spec.x_key,
            y_key=spec.y_key,
            transform=transform,
            strict=spec.strict,
        )

    if kind == "pcam_h5":
        if spec.strict:
            # Allow either:
            #   - explicit single-file H5 via h5_path_template
            #   - explicit paired (x/y) H5 via x_path_template/y_path_template
            if spec.h5_path_template is not None:
                h5_path = spec.h5_path_template.format(split=split)
                if not Path(h5_path).exists():
                    raise FileNotFoundError(f"Strict mode: H5 file not found: {h5_path}")
                return H5PatchDataset(
                    h5_path=str(h5_path),
                    images_key=spec.images_key,
                    labels_key=spec.labels_key,
                    transform=transform,
                    strict=spec.strict,
                )
            if spec.x_path_template is not None and spec.y_path_template is not None:
                if spec.split_name_map is None:
                    raise KeyError(
                        "Strict mode: split_name_map must be specified for paired PCam H5."
                    )
                return H5PairDataset(
                    data_root=spec.data_root,
                    split=split,
                    x_path_template=spec.x_path_template,
                    y_path_template=spec.y_path_template,
                    split_name_map=spec.split_name_map,
                    x_key=spec.x_key,
                    y_key=spec.y_key,
                    transform=transform,
                    strict=spec.strict,
                )
            raise KeyError(
                "Strict mode: for kind='pcam_h5', provide either h5_path_template OR both x_path_template and y_path_template."
            )
        # PCam H5 in this repo is treated as generic H5 patch dataset.
        # Accept either:
        #   - data_root/pcam/*.h5 (torchvision-style)
        #   - data_root/*.h5 (our typical layout used by exp20/exp92)
        root = Path(spec.data_root)
        if not root.exists():
            raise FileNotFoundError(f"PCam H5 root not found: {root}")

        # candidate dirs
        cand_dirs = [root]
        if (root / "pcam").exists():
            cand_dirs.insert(0, root / "pcam")

        h5s: List[Path] = []
        for d in cand_dirs:
            h5s = sorted(d.glob("*.h5"))
            if h5s:
                break
        if not h5s:
            raise FileNotFoundError(f"No .h5 found under PCam root: {root} (or {root/'pcam'})")

        # prefer split-specific file names if present
        split_l = split.lower()
        picked = None
        for p in h5s:
            name = p.name.lower()
            if split_l in name:
                picked = p
                break
        if picked is None:
            # heuristic: prefer ones containing 'pcam'
            for p in h5s:
                if "pcam" in p.name.lower():
                    picked = p
                    break
        if picked is None:
            picked = h5s[0]

        return H5PatchDataset(
            h5_path=str(picked),
            images_key=spec.images_key,
            labels_key=spec.labels_key,
            transform=transform,
            strict=spec.strict,
        )

    if kind == "h5":
        if spec.h5_path_template is None:
            raise ValueError("For kind='h5', provide h5_path_template, e.g. '/path/{split}.h5'")
        h5_path = spec.h5_path_template.format(split=split)
        if not Path(h5_path).exists():
            raise FileNotFoundError(f"H5 file not found: {h5_path}")
        return H5PatchDataset(
            h5_path=h5_path,
            images_key=spec.images_key,
            labels_key=spec.labels_key,
            transform=transform,
            strict=spec.strict,
        )

    raise ValueError(f"Unknown dataset kind: {spec.kind}")


def build_ssl_loader(
    data_root: str,
    split: str,
    transform,
    batch_size: int,
    num_workers: int,
    shuffle: bool = True,
    n_samples: Optional[int] = None,
    seed: int = 0,
    drop_last: bool = True,
    dataset_kind: str = "imagefolder",
    dataset_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[DataLoader, int]:
    """
    SSL loader builder.

    Backward compatible default: dataset_kind="imagefolder".

    For pcam_h5:
      dataset_kind="pcam_h5"
      data_root should point to H5 root (expects root/pcam/*.h5).

    For generic h5:
      dataset_kind="h5"
      dataset_kwargs should include:
        - h5_path_template="/path/{split}.h5"
        - (optional) images_key / labels_key
    """
    dataset_kwargs = dataset_kwargs or {}

    spec = DatasetSpec(
        kind=dataset_kind,
        data_root=data_root,
        h5_path_template=dataset_kwargs.get("h5_path_template", None),
        images_key=dataset_kwargs.get("images_key", "images"),
        labels_key=dataset_kwargs.get("labels_key", "labels"),
        x_path_template=dataset_kwargs.get("x_path_template", None),
        y_path_template=dataset_kwargs.get("y_path_template", None),
        split_name_map=dataset_kwargs.get("split_name_map", None),
        x_key=dataset_kwargs.get("x_key", None),
        y_key=dataset_kwargs.get("y_key", None),
        strict=bool(dataset_kwargs.get("strict", False)),
    )

    ds = build_dataset(spec, split, transform=transform)

    if n_samples is not None and n_samples < len(ds):
        rng = random.Random(seed)
        idx = list(range(len(ds)))
        rng.shuffle(idx)
        idx = idx[:n_samples]
        ds = Subset(ds, idx)

    g = _make_torch_generator(seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=g,
        pin_memory=True,
        drop_last=drop_last,
    )
    return loader, len(ds)


def make_or_load_split_indices(
    indices_dir: str,
    *,
    dataset_spec: DatasetSpec,
    img_size: int,
    seed: int = 0,
    n_samples: int | None = None,
) -> Tuple[Dict[str, np.ndarray], str]:
    """
    Save fixed indices per split for reproducibility.

    IMPORTANT:
      - indices are defined in the dataset's native ordering (H5 index or ImageFolder ordering).
      - For H5 datasets, this is stable across runs.
      - For ImageFolder, ordering depends on file listing; recommended only if data are frozen.

    indices_hash: simple deterministic hash (sum + lens).
    """
    indices_dir = str(ensure_dir(indices_dir))
    out: Dict[str, np.ndarray] = {}

    meta = {
        "dataset_kind": dataset_spec.kind,
        "data_root": dataset_spec.data_root,
        "h5_path_template": dataset_spec.h5_path_template,
        "images_key": dataset_spec.images_key,
        "labels_key": dataset_spec.labels_key,
        "img_size": img_size,
        "seed": seed,
        "n_samples": n_samples,
    }

    for split in ["train", "val", "test"]:
        p = Path(indices_dir) / f"indices_{split}.npy"
        if p.exists():
            out[split] = np.load(p)
            continue

        # Deterministic transform for length only
        ds = build_dataset(dataset_spec, split, transform=_probe_transform(img_size))
        idx = np.arange(len(ds), dtype=np.int64)

        if n_samples is not None and n_samples < len(idx):
            rng = np.random.RandomState(seed + (0 if split == "train" else 13 if split == "val" else 29))
            rng.shuffle(idx)
            idx = idx[:n_samples]

        np.save(p, idx)
        out[split] = idx

    h = {
        "train": int(np.sum(out["train"]) % (2**31 - 1)),
        "val": int(np.sum(out["val"]) % (2**31 - 1)),
        "test": int(np.sum(out["test"]) % (2**31 - 1)),
        "lens": {k: int(len(v)) for k, v in out.items()},
        **meta,
    }
    indices_hash = f"sum-{h['train']}-{h['val']}-{h['test']}-len-{h['lens']['train']}-{h['lens']['val']}-{h['lens']['test']}"
    save_json({"indices_hash": indices_hash, "meta": meta, "summary": h}, Path(indices_dir) / "indices_meta.json")
    return out, indices_hash


def build_probe_loaders_from_indices(
    *,
    dataset_spec: DatasetSpec,
    img_size: int,
    batch_size: int,
    num_workers: int,
    indices: Dict[str, np.ndarray],
) -> Dict[str, DataLoader]:
    loaders: Dict[str, DataLoader] = {}
    t = _probe_transform(img_size)

    for split in ["train", "val", "test"]:
        ds = build_dataset(dataset_spec, split, transform=t)
        idx = indices[split].tolist()
        ds = Subset(ds, idx)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,          # deterministic
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
    return loaders
