from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


@dataclass
class GaitTrace:
    trace_id: str
    subject: str
    split: str          # "train" or "test"
    data: np.ndarray     # (T_trace, 242) float32
    label: int           # 0=normal (healthy), 1=anomalous (NSCLBP); trace-level


def _row_range_label(labels: np.ndarray, row_start: int, row_end: int) -> int:
    seg = labels[row_start:row_end]
    frac_anom = float(seg.mean()) if seg.size else 0.0
    if 0.02 < frac_anom < 0.98:
        raise ValueError(
            f"Gait row range [{row_start}:{row_end}) is not uniformly labeled "
            f"(anomalous fraction={frac_anom:.3f}); Appendix F expects whole-trial labels."
        )
    return int(round(frac_anom))


def load_gait_traces(data_root: str, gait_subdir: str = "gait_update") -> List[GaitTrace]:
    """Load all Gait traces (train+test) directly from
    `<data_root>/<gait_subdir>/{train.csv,test.csv,test_label.csv,trace_manifest.json}`.
    """
    import json

    root = Path(data_root) / gait_subdir
    train_csv = root / "train.csv"
    test_csv = root / "test.csv"
    test_label_csv = root / "test_label.csv"
    manifest_path = root / "trace_manifest.json"
    for p in (train_csv, test_csv, test_label_csv, manifest_path):
        if not p.exists():
            raise FileNotFoundError(f"Gait file missing: {p}")

    manifest = json.loads(manifest_path.read_text())

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    test_label_df = pd.read_csv(test_label_csv)
    label_col = "label" if "label" in test_label_df.columns else test_label_df.columns[-1]
    test_labels = test_label_df[label_col].to_numpy()

    if "label" in test_df.columns:
        test_df = test_df.drop(columns=["label"])

    train_arr = np.nan_to_num(train_df.to_numpy(dtype=np.float32))
    test_arr = np.nan_to_num(test_df.to_numpy(dtype=np.float32))
    assert train_arr.shape[1] == test_arr.shape[1], (
        f"gait train/test feature-column mismatch: {train_arr.shape[1]} vs {test_arr.shape[1]}"
    )

    traces: List[GaitTrace] = []
    for i, rec in enumerate(manifest["train"]):
        rs, re = rec["row_start"], rec["row_end"]
        traces.append(GaitTrace(
            trace_id=f"train_{i:03d}_{rec['subject']}",
            subject=rec["subject"],
            split="train",
            data=train_arr[rs:re],
            label=0,  # Appendix F: all training traces are from healthy (normal) subjects
        ))
    for i, rec in enumerate(manifest["test"]):
        rs, re = rec["row_start"], rec["row_end"]
        label = int(rec["label"]) if "label" in rec else _row_range_label(test_labels, rs, re)
        traces.append(GaitTrace(
            trace_id=f"test_{i:03d}_{rec['subject']}",
            subject=rec["subject"],
            split="test",
            data=test_arr[rs:re],
            label=label,
        ))
    return traces
