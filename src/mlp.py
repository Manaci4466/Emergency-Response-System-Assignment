"""@brief Phase 5 (A2): a multilayer perceptron written by hand in numpy (DL1).

Network (H > 0): x (80) -> z1 = x W1 + b1 -> a1 = ReLU(z1) (H) -> y = a1 W2 + b2 (18, linear).
H = 0 gives the linear model y = x W + b (the "linear" baseline, same trainer).
Loss: quadratic loss L = 0.5 * mean over samples AND outputs of (y - target)^2.
Backpropagation (chain rule, from the output back to the input):
  dL/dy  = (y - target) / (N * K)                 N samples, K outputs
  dL/dW2 = a1^T dL/dy,      dL/db2 = Σ_rows dL/dy
  dL/da1 = dL/dy W2^T,      dL/dz1 = dL/da1 * [z1 > 0]   (ReLU derivative)
  dL/dW1 = x^T dL/dz1,      dL/db1 = Σ_rows dL/dz1
Training: mini-batch gradient descent (batch 64, shuffled every epoch with a fixed seed),
w <- w - learning_rate * dL/dw; He initialisation W ~ N(0, 2 / fan_in), biases 0.
Early stopping: after every epoch compute the validation loss; keep the weights of the best epoch and
stop after `patience` epochs without improvement.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MLP:
    """@brief Weights of the network; hidden = 0 means a linear model.

    @par Fields
    - layers: list of (W, b) pairs, input to output.
    """
    layers: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

    @staticmethod
    def create(n_in: int, hidden: int, n_out: int, seed: int) -> "MLP":
        """@brief He-initialised network with a fixed seed.
        @param n_in Number of inputs.
        @param hidden Hidden units (0 = linear model).
        @param n_out Number of outputs.
        @param seed Random seed.
        @return The network.
        """
        rng = np.random.default_rng(seed)
        sizes = [n_in, hidden, n_out] if hidden > 0 else [n_in, n_out]
        return MLP([(rng.normal(0.0, np.sqrt(2.0 / a), size=(a, b)), np.zeros(b))
                    for a, b in zip(sizes, sizes[1:])])

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """@brief Forward pass; ReLU after every layer except the last.
        @param x Inputs, shape (N, n_in).
        @return (outputs (N, n_out), cache of (layer input, pre-activation) per layer).
        """
        cache = []
        a = x
        for k, (w, b) in enumerate(self.layers):
            z = a @ w + b
            cache.append((a, z))
            a = z if k == len(self.layers) - 1 else np.maximum(z, 0.0)  # ReLU on hidden layers
        return a, cache

    def predict(self, x: np.ndarray) -> np.ndarray:
        """@brief Outputs for inputs x.
        @param x Inputs (N, n_in).
        @return Outputs (N, n_out).
        """
        return self.forward(x)[0]

    def loss(self, x: np.ndarray, y: np.ndarray) -> float:
        """@brief Quadratic loss 0.5 * mean squared error.
        @param x Inputs.
        @param y Targets.
        @return The loss.
        """
        return float(0.5 * np.mean((self.predict(x) - y) ** 2))

    def gradients(self, x: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """@brief Backpropagation: dL/dW and dL/db for every layer (see the module docstring).
        @param x Inputs (N, n_in).
        @param y Targets (N, n_out).
        @return (dW, db) per layer, same order as layers.
        """
        out, cache = self.forward(x)
        delta = (out - y) / out.size  # dL/dy for L = 0.5 * mean((y - t)^2)
        grads = []
        for k in range(len(self.layers) - 1, -1, -1):
            a_in, _ = cache[k]
            w, _ = self.layers[k]
            grads.append((a_in.T @ delta, delta.sum(axis=0)))
            if k > 0:
                _, z_prev = cache[k - 1]
                delta = (delta @ w.T) * (z_prev > 0)  # through the ReLU of the previous layer
        return grads[::-1]

    def to_json(self) -> list[dict]:
        """@brief JSON-friendly weights.
        @return [{"W": nested list, "b": list}, ...].
        """
        return [{"W": w.tolist(), "b": b.tolist()} for w, b in self.layers]

    @staticmethod
    def from_json(data: list[dict]) -> "MLP":
        """@brief Rebuild a network saved with to_json.
        @param data The saved layers.
        @return The network.
        """
        return MLP([(np.array(d["W"], dtype=float), np.array(d["b"], dtype=float)) for d in data])


@dataclass(frozen=True)
class TrainResult:
    """@brief Outcome of one training run.

    @par Fields
    - model: the weights of the best epoch.
    - best_epoch: epoch (1-based) with the lowest validation loss.
    - best_val_loss: that loss.
    - history: (epoch, training loss, validation loss) per epoch.
    """
    model: MLP
    best_epoch: int
    best_val_loss: float
    history: list[tuple[int, float, float]]


def train(model: MLP, x: np.ndarray, y: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
          learning_rate: float, seed: int, batch: int = 64, max_epochs: int = 1000,
          patience: int = 20) -> TrainResult:
    """@brief Mini-batch gradient descent with early stopping on the validation loss.
    @param model Initial network (updated in place; the best weights are returned).
    @param x Training inputs (already standardised).
    @param y Training targets.
    @param x_val Validation inputs (standardised with the TRAINING scaler).
    @param y_val Validation targets.
    @param learning_rate Step size.
    @param seed Seed for the shuffling.
    @param batch Mini-batch size.
    @param max_epochs Upper bound on epochs.
    @param patience Stop after this many epochs without a better validation loss.
    @return The TrainResult (best weights, best epoch, history).
    """
    rng = np.random.default_rng(seed)
    best = (np.inf, 0, [(w.copy(), b.copy()) for w, b in model.layers])
    history = []
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            for k, (dw, db) in enumerate(model.gradients(x[idx], y[idx])):
                w, b = model.layers[k]
                model.layers[k] = (w - learning_rate * dw, b - learning_rate * db)
        train_loss, val_loss = model.loss(x, y), model.loss(x_val, y_val)
        history.append((epoch, train_loss, val_loss))
        if val_loss < best[0]:
            best = (val_loss, epoch, [(w.copy(), b.copy()) for w, b in model.layers])
        elif epoch - best[1] >= patience:  # early stopping
            break
    return TrainResult(MLP(best[2]), best[1], best[0], history)
