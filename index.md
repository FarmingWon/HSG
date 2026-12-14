---
layout: project
title: HSG/
project: HSG
repo: datascience-labs/HSG
permalink: /:path/:basename:output_ext
---

# Hyperspherical State Geometry: Learning Normal State Manifolds for Temporal Anomaly Detection

This repository contains the source code and representative data for the AAAI 2027 paper **"Hyperspherical State Geometry: Learning Normal State Manifolds for Temporal Anomaly Detection."**

---

## Overview

<p align="center">
  <img src="fig/overview.png" width="850" alt="Overview of Hyperspherical State Geometry">
</p>

We propose **Hyperspherical State Geometry (HSG)**, a state-centric framework for temporal anomaly detection. Unlike conventional observation-centric approaches, HSG learns normal state manifolds on the unit hypersphere and characterizes temporal state transitions through geometric descriptors.

HSG captures both the position and temporal dynamics of system states, enabling anomaly detection without modifying existing downstream detectors.

---

## ✨ Key Components

| Component | Description |
|---|---|
| **Hyperspherical State Modeling** | Maps temporal windows onto the unit hypersphere through an encoder trained exclusively on normal data |
| **Normal State Prototypes** | Models multiple normal states using a mixture of von Mises-Fisher distributions |
| **Geometric State Descriptors** | Characterizes state trajectories through position deviation, angular speed, speed change, and turning rate |
| **Detector-Agnostic Anomaly Detection** | Integrates geometric descriptors with existing anomaly detection algorithms without modifying their detection mechanisms |

---

## 🚀 Installation

### Requirements

- Docker

Build the Docker image:

```bash
docker build -t hsg .
```

Start the Docker container:

```bash
docker run --gpus all -it hsg
```

---

## 📂 Datasets

We evaluate HSG on eight temporal anomaly detection benchmark datasets covering industrial systems, spacecraft telemetry, server monitoring, and human gait.

| Dataset | Domain |
|---|---|
| SWaT | Industrial Water Treatment |
| WADI | Water Distribution |
| PSM | Server Monitoring |
| SMAP | Spacecraft Telemetry |
| MSL | Spacecraft Telemetry |
| SMD | Server Monitoring |
| HAI | Industrial Control Systems |
| Gait | Human Movement |

Representative subsets of the eight datasets are provided under the following directory:

```text
data/
└── representative_subset/
```

These subsets are provided to facilitate experimental reproduction.

---

## 📁 Repository Structure

```text
HSG/
├── src/
├── configs/
│   └── models/
│       └── hsg_config.yaml
├── scripts/
│   ├── run_experiment1.py
│   └── run_experiment2.py
├── data/
│   └── representative_subset/
├── tests/
└── run_all.sh
```

| Directory / File | Description |
|---|---|
| `src/` | HSG encoder, geometric operations, descriptors, detectors, and evaluation |
| `configs/` | Experimental configuration shared across all eight datasets |
| `scripts/` | Training and evaluation scripts |
| `data/` | Representative benchmark subsets |
| `tests/` | Unit tests for geometric operations, losses, descriptors, and trace-boundary isolation |

---

## 🏋️ Training and Evaluation

Run the following command inside the Docker container to execute all experiments:

```bash
bash run_all.sh
```

### Experiment 1: Temporal Anomaly Detection

Trains the HSG encoder using normal-only data and evaluates anomaly detection performance.

```text
scripts/run_experiment1.py
```

### Experiment 2: Detector-Agnostic Evaluation

Evaluates HSG representations across different downstream anomaly detectors using a frozen encoder.

```text
scripts/run_experiment2.py
```

The supported dataset arguments are:

```text
swat wadi psm smap msl smd hai gait
```

All eight datasets use the same experimental configuration:

```text
configs/models/hsg_config.yaml
```

Experimental results are saved to:

```text
results/
├── experiment1/
│   └── exp1_results.csv
└── experiment2/
    └── exp2_results.csv
```

---

## Results

### Experiment 1: Temporal Anomaly Detection

<p align="center">
  <img src="fig/experiment1.png" width="950">
</p>

HSG-2nd achieves the highest AUROC on four out of five multi-trace datasets, with up to 13.41 percentage improvement in AUPRC over the strongest baseline.

### Experiment 2: Detector-Agnostic Evaluation

<p align="center">
  <img src="fig/experiment2.png" width="650">
</p>

HSG-2nd consistently improves LOF and IF across the evaluated datasets, demonstrating the effectiveness of geometric state representations without modifying existing detection mechanisms.

The tables report results from the full benchmark experiments in the paper. Results obtained using the provided representative subsets may differ.

---

## License

This repository is released under the **Non-Commercial Research License** and is intended solely for non-commercial academic and scientific research purposes.

Commercial use requires prior written permission from the copyright holder.

For commercial licensing inquiries, please contact **sjchun@dau.ac.kr**.

Please refer to the [LICENSE](./LICENSE) file for further details. Third-party datasets and dependencies remain subject to their respective licenses.

Copyright (c) 2026 Data Science Lab. All rights reserved.

---

## References

If you use our dataset or useful in your research, please kindly cite our papers.

```bibtex
```
