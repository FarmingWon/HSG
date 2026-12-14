import csv
from pathlib import Path
from typing import Any, Dict

RESULT_COLUMNS = [
    "dataset", "dataset_group", "method", "representation", "detector", "seed",
    "window_size", "stride", "hidden_dim", "state_dim", "num_prototypes",
    "loss_weights", "threshold_method", "point_adjustment",
    "num_train_points", "num_test_points", "num_train_windows", "num_test_windows",
    "num_evaluated_points", "auroc", "auprc", "f1",
    "training_time_sec", "inference_time_sec",
]


def write_result_row(path: str, **fields: Any) -> Dict[str, Any]:
    fields.pop("config_hash", None)
    fields.pop("code_version", None)
    fields.pop("status", None)
    missing = [c for c in RESULT_COLUMNS if c not in fields]
    if missing:
        raise ValueError(f"write_result_row missing required columns: {missing}")
    row = {c: fields[c] for c in RESULT_COLUMNS}

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = out_path.exists()
    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return row
