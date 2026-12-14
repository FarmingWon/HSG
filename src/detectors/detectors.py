from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


def fit_predict_lof(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    k = min(20, max(2, train.shape[0] - 1))
    clf = LocalOutlierFactor(n_neighbors=k, novelty=True, contamination=0.05)
    clf.fit(train)
    # decision_function: higher = more normal; negate for higher = more anomalous.
    return -clf.decision_function(test)


def fit_predict_isolation_forest(train: np.ndarray, test: np.ndarray, seed: int = 42) -> np.ndarray:
    clf = IsolationForest(contamination=0.05, random_state=seed)
    clf.fit(train)
    return -clf.decision_function(test)


def fit_predict_ocsvm(train: np.ndarray, test: np.ndarray, kernel: str = "rbf") -> np.ndarray:
    clf = OneClassSVM(nu=0.05, gamma="scale", kernel=kernel)
    clf.fit(train)
    return -clf.decision_function(test)


class _DeepSVDDNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, latent_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x):
        return self.net(x)


def fit_predict_deep_svdd(train: np.ndarray, test: np.ndarray, seed: int = 42,
                           hidden_dim: int = 64, latent_dim: int = 16, epochs: int = 20) -> np.ndarray:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _DeepSVDDNet(train.shape[1], hidden_dim, latent_dim).to(device)
    train_t = torch.from_numpy(train).float().to(device)
    test_t = torch.from_numpy(test).float().to(device)

    with torch.no_grad():
        center = net(train_t).mean(dim=0)
        center[(center.abs() < 1e-6)] = 1e-6  # avoid a trivial all-zero center

    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    net.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = ((net(train_t) - center) ** 2).sum(dim=-1).mean()
        loss.backward()
        optimizer.step()

    net.eval()
    with torch.no_grad():
        scores = ((net(test_t) - center) ** 2).sum(dim=-1).cpu().numpy()
    return scores


DETECTOR_FNS = {
    "lof": fit_predict_lof,
    "isolation_forest": fit_predict_isolation_forest,
    "ocsvm_rbf": lambda train, test: fit_predict_ocsvm(train, test, kernel="rbf"),
    "ocsvm_linear": lambda train, test: fit_predict_ocsvm(train, test, kernel="linear"),
    "deep_svdd": fit_predict_deep_svdd,
}
