import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.windowing import make_windows
from models.hsg_encoder import HSGEncoder
from state_geometry import GeometricPerturbationScorer, RobustDescriptorStandardizer, DEFAULT_WEIGHTS, HSG_1ST_WEIGHTS
from evaluation.metrics import compute_metrics
from evaluation.thresholds import pot_threshold, percentile_threshold
from evaluation.result_schema import write_result_row
from evaluation.gait_pooling import pool_all_traces
from utils.seeding import set_global_seed
from utils.checkpoint import save_inference_checkpoint

REPO_ROOT = Path(__file__).parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "models" / "hsg_config.yaml"

DATASET_GROUP = {
    "swat": "single_trace", "wadi": "single_trace", "psm": "single_trace",
    "smap": "multi_trace", "msl": "multi_trace", "smd": "multi_trace",
    "hai": "multi_trace", "gait": "multi_trace",
}
SUBSET_DIRNAME = {
    "swat": "SWAT", "wadi": "WADI", "psm": "PSM", "smap": "SMAP",
    "msl": "MSL", "smd": "SMD", "hai": "HAI", "gait": "Gait",
}


class Trace:
    def __init__(self, trace_id, data, label=None, point_labels=None):
        self.trace_id = trace_id
        self.data = data
        self.label = label  # None for point-level datasets; 0/1 for Gait
        self.point_labels = point_labels  # per-row labels, point-level datasets only


def load_subset_traces(dataset: str, data_root: Path):
    subset_dir = data_root / SUBSET_DIRNAME[dataset]
    manifest = json.loads((subset_dir / "manifest.json").read_text())

    if dataset in ("swat", "wadi", "psm", "hai"):
        train = pd.read_csv(subset_dir / "train.csv").to_numpy(dtype=np.float32)
        test = pd.read_csv(subset_dir / "test.csv").to_numpy(dtype=np.float32)
        test_labels = pd.read_csv(subset_dir / "test_label.csv")["label"].to_numpy(dtype=np.int64)
        return [Trace("train", train)], [Trace("test", test, point_labels=test_labels)], test_labels, True

    if dataset in ("smd", "smap", "msl"):
        train_traces, test_traces, all_test_labels = [], [], []
        for entry in manifest["entities"]:
            eid = entry["entity_id"]
            e_dir = subset_dir / str(eid)
            train = pd.read_csv(e_dir / "train.csv").to_numpy(dtype=np.float32)
            test = pd.read_csv(e_dir / "test.csv").to_numpy(dtype=np.float32)
            labels = pd.read_csv(e_dir / "test_label.csv")["label"].to_numpy(dtype=np.int64)
            train_traces.append(Trace(f"train_{eid}", train))
            test_traces.append(Trace(f"test_{eid}", test, point_labels=labels))
            all_test_labels.append(labels)
        return train_traces, test_traces, np.concatenate(all_test_labels), True

    if dataset == "gait":
        train_traces, test_traces, test_labels = [], [], []
        for entry in manifest["traces"]:
            fpath = subset_dir / f"{entry['trace_id']}.csv"
            arr = pd.read_csv(fpath).to_numpy(dtype=np.float32)
            tr = Trace(entry["trace_id"], arr, label=entry["label"])
            if entry["split"] == "train":
                train_traces.append(tr)
            else:
                test_traces.append(tr)
                test_labels.append(entry["label"])
        return train_traces, test_traces, np.array(test_labels, dtype=np.int64), False

    raise ValueError(f"Unknown dataset {dataset}")


def standardize(train_traces, other_traces_lists):
    all_train = np.concatenate([t.data for t in train_traces], axis=0)
    mean = all_train.mean(axis=0)
    std = all_train.std(axis=0)
    std[std < 1e-8] = 1.0
    for t in train_traces:
        t.data = (t.data - mean) / std
    for traces in other_traces_lists:
        for t in traces:
            t.data = (t.data - mean) / std
    return mean, std


def train_hsg_encoder(train_traces, val_traces, config, device, seed):
    input_dim = train_traces[0].data.shape[1]
    model = HSGEncoder(
        input_dim=input_dim, hidden_dim=config["hidden_dim"], num_layers=config["num_layers"],
        dropout=config["dropout"], num_prototypes=config["num_prototypes"],
        use_geometry_loss=config["use_geometry_loss"], use_geometry_score=config["use_geometry_score"],
        geometry_mode=config["geometry_mode"], lambda_geometry=config["lambda_geometry"],
        low_speed_threshold=config["low_speed_threshold"],
        use_soft_compactness=config["use_soft_compactness"], tau_p=config["tau_p"],
        use_usage_balance_loss=config["use_usage_balance_loss"], lambda_usage_balance=config["lambda_usage_balance"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])

    window_size, stride = config["window_size"], config["stride"]
    train_windows = [make_windows(t.data, window_size, stride, trace_id=t.trace_id) for t in train_traces]
    train_windows = [w for w in train_windows if w.windows.shape[0] > 0]
    val_windows = [make_windows(t.data, window_size, stride, trace_id=t.trace_id) for t in val_traces]
    val_windows = [w for w in val_windows if w.windows.shape[0] > 0]

    # Prototype init from one no-grad pass over all train windows.
    with torch.no_grad():
        all_h = []
        for wt in train_windows:
            x = torch.from_numpy(wt.windows).float().to(device)
            all_h.append(model.encode(x))
        model.initialize_center(model.project(torch.cat(all_h, dim=0)))

    best_val_loss = float("inf")
    epochs_since_improve = 0
    best_state = None
    for epoch in range(config["max_epochs"]):
        model.train()
        for wt in train_windows:
            x = torch.from_numpy(wt.windows).float().to(device)
            n = x.shape[0]
            prev_h = prev_prev_h = None
            for start in range(0, n, config["batch_size"]):
                batch = x[start:start + config["batch_size"]]
                h = model(batch)
                loss = model.compute_train_loss(h, prev_h, config, prev_prev_h=prev_prev_h)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
                optimizer.step()
                model.normalize_center()
                with torch.no_grad():
                    h_det = model(batch).detach()
                prev_prev_h = h_det[-2:-1] if h_det.shape[0] >= 2 else prev_h
                prev_h = h_det[-1:]

        model.eval()
        with torch.no_grad():
            val_losses = []
            for wt in val_windows:
                x = torch.from_numpy(wt.windows).float().to(device)
                prev_h = prev_prev_h = None
                for start in range(0, x.shape[0], config["batch_size"]):
                    batch = x[start:start + config["batch_size"]]
                    h = model(batch)
                    val_losses.append(model.compute_train_loss(h, prev_h, config, prev_prev_h=prev_prev_h).item())
                    prev_prev_h = h[-2:-1] if h.shape[0] >= 2 else prev_h
                    prev_h = h[-1:]
            val_loss = float(np.mean(val_losses)) if val_losses else 0.0

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= config["patience"]:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def compute_descriptors_for_traces(model, traces, config, device):
    window_size, stride = config["window_size"], config["stride"]
    names = ["theta", "omega", "alpha", "rho"]
    out = {n: [] for n in names}
    valid_masks = []
    window_labels = []
    trace_ranges = []
    cursor = 0
    model.eval()
    with torch.no_grad():
        for t in traces:
            wt = make_windows(t.data, window_size, stride, labels=t.point_labels, trace_id=t.trace_id)
            if wt.windows.shape[0] == 0:
                trace_ranges.append((t.trace_id, cursor, cursor))
                continue
            x = torch.from_numpy(wt.windows).float().to(device)
            h = model(x)
            geo = model._geometry_descriptors(h, None, None, config["geometry_mode"])
            for n in names:
                out[n].append(geo[n].cpu().numpy())
            valid_masks.append(geo["valid_mask"].cpu().numpy())
            window_labels.append(wt.window_labels)
            n_w = wt.windows.shape[0]
            trace_ranges.append((t.trace_id, cursor, cursor + n_w))
            cursor += n_w
    descriptors = {n: (np.concatenate(v) if v else np.zeros(0, dtype=np.float32)) for n, v in out.items()}
    valid_mask = np.concatenate(valid_masks) if valid_masks else np.zeros(0, dtype=bool)
    window_labels = np.concatenate(window_labels) if window_labels else np.zeros(0, dtype=np.int64)
    return descriptors, valid_mask, window_labels, trace_ranges


def run_one_method(method_name, weights, train_desc, train_valid, val_desc, val_valid,
                    test_desc, test_valid, test_window_labels, test_labels_point_level,
                    trace_ranges, trace_objs, is_gait, config, dataset):
    scorer = GeometricPerturbationScorer(weights=weights)
    train_t = {k: torch.from_numpy(v) for k, v in train_desc.items()}
    scorer.fit(train_t, valid_mask=torch.from_numpy(train_valid))

    def score_of(desc):
        d_t = {k: torch.from_numpy(v) for k, v in desc.items()}
        return scorer.score(d_t)["phi"].numpy()

    val_scores_all = score_of(val_desc)
    test_scores_all = score_of(test_desc)

    val_mask_frac = 1.0 - float(val_valid.mean()) if len(val_valid) else 0.0
    test_mask_frac = 1.0 - float(test_valid.mean()) if len(test_valid) else 0.0
    print(f"  [{dataset}/{method_name}] masking fraction: val={val_mask_frac:.3f} test={test_mask_frac:.3f}")

    val_scores = val_scores_all[val_valid]
    test_scores = test_scores_all[test_valid]

    if not np.isfinite(val_scores).all() or not np.isfinite(test_scores).all():
        raise SystemExit(f"Experiment 1 FAILED ({dataset}/{method_name}): non-finite anomaly scores")

    if is_gait:
        threshold = pot_threshold(val_scores) if len(val_scores) >= 10 else percentile_threshold(val_scores, 95)
        # Pool per-trace window scores (top-10%-mean), Appendix D.2
        per_trace_scores = []
        for trace_id, s, e in trace_ranges:
            trace_valid = test_valid[s:e]
            per_trace_scores.append(test_scores_all[s:e][trace_valid])
        trace_pooled = pool_all_traces(per_trace_scores)
        y_true = np.array([t.label for t in trace_objs], dtype=np.int64)
        metrics = compute_metrics(y_true, trace_pooled, threshold, point_adjust=False)
        num_eval = len(trace_pooled)
    else:
        threshold = pot_threshold(val_scores) if len(val_scores) >= 10 else percentile_threshold(val_scores, 95)
        metrics = compute_metrics(test_window_labels[test_valid], test_scores, threshold, point_adjust=False)
        num_eval = len(test_scores)

    return metrics, num_eval, threshold


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(DATASET_GROUP.keys()))
    p.add_argument("--data-root", default=str(REPO_ROOT / "data" / "representative_subset"))
    p.add_argument("--output-dir", default=str(REPO_ROOT / "results" / "experiment1"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = yaml.safe_load(CONFIG_PATH.read_text())
    config.update({"window_size": 10, "stride": 1, "batch_size": 128})  # Table 5, shared across datasets

    t0 = time.time()
    train_traces, test_traces, test_labels, point_level = load_subset_traces(args.dataset, Path(args.data_root))

    # Paper Appendix D.1: 90:10 chronological split per trace into train/val.
    val_traces = []
    for t in train_traces:
        n = len(t.data)
        split = int(n * 0.9)
        val_traces.append(Trace(t.trace_id + "_val", t.data[split:], t.label))
        t.data = t.data[:split]

    standardize(train_traces, [val_traces, test_traces])

    model = train_hsg_encoder(train_traces, val_traces, config, device, args.seed)
    training_time = time.time() - t0

    t1 = time.time()
    train_desc, train_valid, _, _ = compute_descriptors_for_traces(model, train_traces, config, device)
    val_desc, val_valid, _, _ = compute_descriptors_for_traces(model, val_traces, config, device)
    test_desc, test_valid, test_window_labels, trace_ranges = compute_descriptors_for_traces(model, test_traces, config, device)
    is_gait = args.dataset == "gait"

    num_train_windows = sum(1 for _ in train_desc["theta"])
    n_train_pts = sum(len(t.data) for t in train_traces)
    n_test_pts = sum(len(t.data) for t in test_traces)

    results_csv = str(Path(args.output_dir) / "exp1_results.csv")
    for method_name, weights in (("HSG-1st", HSG_1ST_WEIGHTS), ("HSG-2nd", DEFAULT_WEIGHTS)):
        metrics, num_eval, threshold = run_one_method(
            method_name, weights, train_desc, train_valid, val_desc, val_valid,
            test_desc, test_valid, test_window_labels,
            point_level, trace_ranges, test_traces, is_gait, config, args.dataset,
        )
        inference_time = time.time() - t1
        loss_weights = {"eta1": config["alpha"], "eta2": config["beta"] * config["lambda_smooth"],
                         "eta3": config["lambda_geometry"], "eta4": config["lambda_proto_sep"]}
        write_result_row(
            results_csv,
            dataset=args.dataset, dataset_group=DATASET_GROUP[args.dataset], method=method_name,
            representation="hyperspherical_second_order" if method_name == "HSG-2nd" else "hyperspherical_first_order",
            detector="phi_readout", seed=args.seed,
            window_size=config["window_size"], stride=config["stride"], hidden_dim=config["hidden_dim"],
            state_dim=config["hidden_dim"], num_prototypes=config["num_prototypes"],
            loss_weights=json.dumps(loss_weights), threshold_method=config["threshold_method"],
            point_adjustment=False, num_train_points=n_train_pts, num_test_points=n_test_pts,
            num_train_windows=num_train_windows, num_test_windows=len(test_window_labels) if not is_gait else len(trace_ranges),
            num_evaluated_points=num_eval, auroc=metrics["auroc"], auprc=metrics["auprc"], f1=metrics["f1_raw"],
            training_time_sec=training_time, inference_time_sec=inference_time,
        )
        print(f"[{args.dataset}/{method_name}] AUROC={metrics['auroc']:.4f} AUPRC={metrics['auprc']:.4f} F1={metrics['f1_raw']:.4f}")

    standardizer = RobustDescriptorStandardizer()
    train_t = {k: torch.from_numpy(v) for k, v in train_desc.items()}
    standardizer.fit(train_t, valid_mask=torch.from_numpy(train_valid))
    ckpt_path = str(Path(args.output_dir) / "checkpoints" / args.dataset / "checkpoint.pt")
    save_inference_checkpoint(ckpt_path, model, standardizer.state_dict(), config,
                               extra={"seed": args.seed, "dataset": args.dataset})
    print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
