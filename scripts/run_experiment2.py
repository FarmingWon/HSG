import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from run_experiment1 import (
    DATASET_GROUP, load_subset_traces, standardize, Trace,
)
from data.windowing import make_windows
from models.hsg_encoder import HSGEncoder
from detectors.detectors import DETECTOR_FNS
from evaluation.metrics import compute_metrics
from evaluation.thresholds import pot_threshold, percentile_threshold
from evaluation.result_schema import write_result_row
from evaluation.gait_pooling import pool_all_traces
from utils.checkpoint import load_inference_checkpoint
from utils.seeding import set_global_seed

REPRESENTATIONS = ["raw", "euclidean_latent",
                    "hyperspherical_first_order", "hyperspherical_second_order"]
DETECTORS = ["lof", "isolation_forest", "ocsvm_rbf", "ocsvm_linear", "deep_svdd"]


def build_representations(model, traces, config, device):
    # Returns dict repr_name -> X (N,dim), a dict repr_name -> valid_mask (N,) bool, window_labels, trace_ranges.
    window_size, stride = config["window_size"], config["stride"]
    raw_list, z_list, first_list, second_list = [], [], [], []
    valid_omega_list, valid_mask_list = [], []
    labels_list = []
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
            z = model.encode(x)
            s = model.project(z)
            geo = model._geometry_descriptors(s, None, None, config["geometry_mode"])
            raw_list.append(wt.windows.reshape(wt.windows.shape[0], -1))
            z_list.append(z.cpu().numpy())
            first_list.append(np.concatenate([s.cpu().numpy(), geo["theta"].cpu().numpy()[:, None],
                                               geo["omega"].cpu().numpy()[:, None]], axis=-1))
            second_list.append(np.concatenate([s.cpu().numpy(), geo["theta"].cpu().numpy()[:, None],
                                                geo["omega"].cpu().numpy()[:, None],
                                                geo["alpha"].cpu().numpy()[:, None],
                                                geo["rho"].cpu().numpy()[:, None]], axis=-1))
            valid_omega_list.append(geo["valid_omega"].cpu().numpy())
            valid_mask_list.append(geo["valid_mask"].cpu().numpy())
            labels_list.append(wt.window_labels)
            n_w = wt.windows.shape[0]
            trace_ranges.append((t.trace_id, cursor, cursor + n_w))
            cursor += n_w

    def cat(lst, dtype=np.float32):
        return np.concatenate(lst, axis=0) if lst else np.zeros((0, 1), dtype=dtype)

    n_total = sum(len(a) for a in labels_list) if labels_list else 0
    always_valid = np.ones(n_total, dtype=bool)
    reps = {
        "raw": cat(raw_list), "euclidean_latent": cat(z_list),
        "hyperspherical_first_order": cat(first_list), "hyperspherical_second_order": cat(second_list),
    }
    valid_masks = {
        "raw": always_valid, "euclidean_latent": always_valid,
        "hyperspherical_first_order": cat(valid_omega_list, dtype=bool) if valid_omega_list else always_valid,
        "hyperspherical_second_order": cat(valid_mask_list, dtype=bool) if valid_mask_list else always_valid,
    }
    window_labels = np.concatenate(labels_list) if labels_list else np.zeros(0, dtype=np.int64)
    return reps, valid_masks, window_labels, trace_ranges


def standardize_rep(train_x: np.ndarray, test_x: np.ndarray):
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std < 1e-8] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(DATASET_GROUP.keys()))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default=str(Path(__file__).parent.parent / "data" / "representative_subset"))
    p.add_argument("--output-dir", default=str(Path(__file__).parent.parent / "results" / "experiment2"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not Path(args.checkpoint).exists():
        print(f"ERROR: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = load_inference_checkpoint(args.checkpoint)
    config = ckpt["config"]
    config.update({"window_size": 10, "stride": 1})

    train_traces, test_traces, _, point_level = load_subset_traces(args.dataset, Path(args.data_root))
    standardize(train_traces, [test_traces])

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
    model.load_state_dict(ckpt["encoder_state_dict"])
    model.eval()  # frozen

    is_gait = args.dataset == "gait"
    train_reps, train_valid_masks, _, _ = build_representations(model, train_traces, config, device)
    test_reps, test_valid_masks, test_window_labels, trace_ranges = build_representations(model, test_traces, config, device)

    results_csv = str(Path(args.output_dir) / "exp2_results.csv")
    for rep_name in REPRESENTATIONS:
        train_valid = train_valid_masks[rep_name]
        test_valid = test_valid_masks[rep_name]
        mask_frac = 1.0 - float(test_valid.mean()) if len(test_valid) else 0.0
        print(f"  [{args.dataset}/{rep_name}] masking fraction: test={mask_frac:.3f}")

        train_x, test_x = standardize_rep(train_reps[rep_name][train_valid], test_reps[rep_name][test_valid])
        rep_labels = test_window_labels[test_valid]
        valid_cumsum = np.concatenate([[0], np.cumsum(test_valid)])
        rep_trace_ranges = [(tid, int(valid_cumsum[s]), int(valid_cumsum[e])) for tid, s, e in trace_ranges]
        if train_x.shape[0] < 2 or test_x.shape[0] < 2:
            continue
        for det_name in DETECTORS:
            t0 = time.time()
            try:
                scores = DETECTOR_FNS[det_name](train_x, test_x) if det_name != "deep_svdd" else \
                    DETECTOR_FNS[det_name](train_x, test_x, seed=args.seed)
            except Exception as exc:
                print(f"  ERROR ({rep_name}/{det_name}): {exc}")
                write_result_row(
                    results_csv, dataset=args.dataset, dataset_group=DATASET_GROUP[args.dataset],
                    method="HSG-detector-matrix", representation=rep_name, detector=det_name, seed=args.seed,
                    window_size=config["window_size"], stride=config["stride"], hidden_dim=config["hidden_dim"],
                    state_dim=config["hidden_dim"], num_prototypes=config["num_prototypes"],
                    loss_weights="{}", threshold_method=config["threshold_method"], point_adjustment=False,
                    num_train_points=sum(len(t.data) for t in train_traces),
                    num_test_points=sum(len(t.data) for t in test_traces),
                    num_train_windows=train_x.shape[0], num_test_windows=test_x.shape[0],
                    num_evaluated_points=0, auroc=float("nan"), auprc=float("nan"), f1=float("nan"),
                    training_time_sec=0.0, inference_time_sec=time.time() - t0,
                )
                continue
            inference_time = time.time() - t0
            if not np.isfinite(scores).all():
                raise SystemExit(f"Experiment 2 FAILED ({args.dataset}/{rep_name}/{det_name}): non-finite scores")

            if is_gait:
                per_trace = [scores[s:e] for _, s, e in rep_trace_ranges]
                pooled = pool_all_traces(per_trace)
                y_true = np.array([t.label for t in test_traces], dtype=np.int64)
                threshold = percentile_threshold(pooled, 95)
                metrics = compute_metrics(y_true, pooled, threshold, point_adjust=False)
                num_eval = len(pooled)
            else:
                threshold = pot_threshold(scores) if len(scores) >= 10 else percentile_threshold(scores, 95)
                metrics = compute_metrics(rep_labels, scores, threshold, point_adjust=False)
                num_eval = len(scores)

            write_result_row(
                results_csv, dataset=args.dataset, dataset_group=DATASET_GROUP[args.dataset],
                method="HSG-detector-matrix", representation=rep_name, detector=det_name, seed=args.seed,
                window_size=config["window_size"], stride=config["stride"], hidden_dim=config["hidden_dim"],
                state_dim=config["hidden_dim"], num_prototypes=config["num_prototypes"],
                loss_weights="{}", threshold_method=config["threshold_method"], point_adjustment=False,
                num_train_points=sum(len(t.data) for t in train_traces),
                num_test_points=sum(len(t.data) for t in test_traces),
                num_train_windows=train_x.shape[0], num_test_windows=test_x.shape[0],
                num_evaluated_points=num_eval, auroc=metrics["auroc"], auprc=metrics["auprc"], f1=metrics["f1_raw"],
                training_time_sec=0.0, inference_time_sec=inference_time,
            )
            print(f"[{args.dataset}/{rep_name}/{det_name}] AUROC={metrics['auroc']:.4f} "
                  f"AUPRC={metrics['auprc']:.4f} F1={metrics['f1_raw']:.4f}")

if __name__ == "__main__":
    main()
