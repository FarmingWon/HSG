import ast
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

Array = np.ndarray


def load_psm(data_root: str) -> Tuple[Array, Array, Array]:
    root = Path(data_root) / "psm"
    train_df = pd.read_csv(root / "train.csv")
    test_df = pd.read_csv(root / "test.csv")
    label_df = pd.read_csv(root / "test_label.csv")
    for df in (train_df, test_df):
        drop = [c for c in df.columns if "timestamp" in c.lower()]
        df.drop(columns=drop, inplace=True, errors="ignore")
    train = np.nan_to_num(train_df.to_numpy(dtype=np.float32))
    test = np.nan_to_num(test_df.to_numpy(dtype=np.float32))
    label_col = "label" if "label" in label_df.columns else label_df.columns[-1]
    labels = label_df[label_col].to_numpy(dtype=np.int64)
    return train, test, labels


def _swat_to_float(df: pd.DataFrame) -> Array:
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    return df.to_numpy(dtype=np.float32)


def load_swat(data_root: str) -> Tuple[Array, Array, Array]:
    root = Path(data_root) / "swat"
    train_df = pd.read_csv(root / "SWaT_Dataset_Normal_v1.csv", sep=None, engine="python")
    test_df = pd.read_csv(root / "SWaT_Dataset_Attack_v0.csv", sep=None, engine="python")

    drop = [c for c in train_df.columns if c.lower().strip() in ("timestamp", "normal/attack")]
    train_df = train_df.drop(columns=drop, errors="ignore")
    train = np.nan_to_num(_swat_to_float(train_df))

    label_col = next((c for c in test_df.columns if "normal" in c.lower() or "attack" in c.lower()), None)
    labels = (test_df[label_col].astype(str).str.strip().str.lower() == "attack").astype(np.int64).to_numpy() \
        if label_col else np.zeros(len(test_df), dtype=np.int64)
    test_df = test_df.drop(columns=[c for c in test_df.columns if c.lower().strip() == "timestamp"] +
                            ([label_col] if label_col else []), errors="ignore")
    test = np.nan_to_num(_swat_to_float(test_df))
    return train, test, labels


def _wadi_header_row(path: Path, max_scan: int = 10) -> int:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for i in range(max_scan):
            line = f.readline()
            if not line:
                break
            if line.split(",")[0].strip().strip('"').lower() == "row":
                return i
    return 0


def load_wadi(data_root: str) -> Tuple[Array, Array, Array]:
    root = Path(data_root) / "wadi"
    train_path = next(root / f for f in ("WADI_14days_new.csv", "WADI_14days.csv") if (root / f).exists())
    test_path = next(root / f for f in
                      ("WADI_attackdata_new.csv", "WADI_attackdataLABELED.csv", "WADI_attackdata.csv")
                      if (root / f).exists())

    train_df = pd.read_csv(train_path, low_memory=False, header=_wadi_header_row(train_path))
    drop = [c for c in train_df.columns if c.lower().strip() in
            ("row", "date", "time", "attack", "attack lable (1:no attack, -1:attack)")]
    train_df = train_df.drop(columns=drop, errors="ignore")
    train = np.nan_to_num(train_df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32))

    test_df = pd.read_csv(test_path, low_memory=False, header=_wadi_header_row(test_path))
    label_col = next((c for c in test_df.columns if "attack" in c.lower() and "lable" in c.lower()), None) \
        or next((c for c in test_df.columns if "attack" in c.lower()), None)
    if label_col:
        labels = (test_df[label_col].fillna(1).to_numpy() == -1).astype(np.int64)  # WADI: -1 = attack
        test_df = test_df.drop(columns=[label_col])
    else:
        labels = np.zeros(len(test_df), dtype=np.int64)
    test_df = test_df.drop(columns=[c for c in test_df.columns if c.lower().strip() in ("row", "date", "time")],
                            errors="ignore")
    test = np.nan_to_num(test_df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32))
    return train, test, labels


def load_hai(data_root: str) -> Tuple[Array, Array, Array]:
    root = Path(data_root) / "hai"
    train_frames = [pd.read_csv(root / f, low_memory=False) for f in ("train1.csv", "train2.csv") if (root / f).exists()]
    train_df = pd.concat(train_frames, ignore_index=True)
    train_df = train_df.drop(columns=[c for c in train_df.columns if c.lower().strip() in ("timestamp", "time", "attack")],
                              errors="ignore")
    train = np.nan_to_num(train_df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32))

    test_frames = [pd.read_csv(root / f, low_memory=False) for f in ("test1.csv", "test2.csv", "test3.csv") if (root / f).exists()]
    test_df = pd.concat(test_frames, ignore_index=True)
    attack_col = next((c for c in test_df.columns if "attack" in c.lower()), None)
    labels = test_df[attack_col].fillna(0).to_numpy(dtype=np.int64) if attack_col else np.zeros(len(test_df), dtype=np.int64)
    if attack_col:
        test_df = test_df.drop(columns=[attack_col])
    test_df = test_df.drop(columns=[c for c in test_df.columns if c.lower().strip() in ("timestamp", "time")], errors="ignore")
    test = np.nan_to_num(test_df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32))
    return train, test, labels


SMD_MACHINES = [
    "machine-1-1", "machine-1-2", "machine-1-3", "machine-1-4", "machine-1-5",
    "machine-1-6", "machine-1-7", "machine-1-8",
    "machine-2-1", "machine-2-2", "machine-2-3", "machine-2-4", "machine-2-5",
    "machine-2-6", "machine-2-7", "machine-2-8", "machine-2-9",
    "machine-3-1", "machine-3-2", "machine-3-3", "machine-3-4", "machine-3-5",
    "machine-3-6", "machine-3-7", "machine-3-8", "machine-3-9", "machine-3-10",
    "machine-3-11",
]


def load_smd(data_root: str, machine_ids=None) -> Dict[str, Tuple[Array, Array, Array]]:
    root = Path(data_root) / "smd"
    ids = machine_ids or [m for m in SMD_MACHINES if (root / "train" / f"{m}.txt").exists()]
    out = {}
    for mid in ids:
        train = np.loadtxt(root / "train" / f"{mid}.txt", delimiter=",").astype(np.float32)
        test = np.loadtxt(root / "test" / f"{mid}.txt", delimiter=",").astype(np.float32)
        labels = np.loadtxt(root / "test_label" / f"{mid}.txt", delimiter=",").astype(np.int64)
        out[mid] = (train, test, labels)
    return out


SMAP_CHANNELS = [
    "P-1", "S-1", "E-1", "E-2", "E-3", "E-4", "E-5", "E-6", "E-7",
    "E-8", "E-9", "E-10", "E-11", "E-12", "E-13", "A-1", "D-1", "P-2",
    "P-3", "D-2", "D-3", "D-4", "A-2", "A-3", "A-4",
]
MSL_CHANNELS = [
    "C-1", "C-2", "D-14", "D-15", "D-16", "F-4", "F-5", "F-7", "F-8",
    "M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "M-7", "P-10", "P-11",
    "P-14", "P-15", "S-2", "T-1", "T-2", "T-3", "T-4", "T-5", "T-8",
]


def _load_nasa_telemetry(data_root: str, subdir: str, all_channels, channels=None) -> Dict[str, Tuple[Array, Array, Array]]:
    root = Path(data_root) / subdir
    labels_path = root / "labeled_anomalies.csv"
    labels_df = pd.read_csv(labels_path) if labels_path.exists() else None
    ids = channels or [c for c in all_channels if (root / "train" / f"{c}.npy").exists()]
    out = {}
    for ch in ids:
        train = np.load(root / "train" / f"{ch}.npy").astype(np.float32)
        if train.ndim == 1:
            train = train.reshape(-1, 1)
        test = np.load(root / "test" / f"{ch}.npy").astype(np.float32)
        if test.ndim == 1:
            test = test.reshape(-1, 1)
        labels = np.zeros(test.shape[0], dtype=np.int64)
        if labels_df is not None:
            row = labels_df[labels_df["chan_id"] == ch]
            if not row.empty:
                for start, end in ast.literal_eval(row["anomaly_sequences"].iloc[0]):
                    labels[start:end + 1] = 1
        out[ch] = (train, test, labels)
    return out


def load_smap(data_root: str, channels=None) -> Dict[str, Tuple[Array, Array, Array]]:
    return _load_nasa_telemetry(data_root, "smap", SMAP_CHANNELS, channels)


def load_msl(data_root: str, channels=None) -> Dict[str, Tuple[Array, Array, Array]]:
    return _load_nasa_telemetry(data_root, "msl", MSL_CHANNELS, channels)
