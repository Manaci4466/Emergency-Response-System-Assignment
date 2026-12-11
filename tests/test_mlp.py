"""Phase 5 (A2) tests: backpropagation is correct and the trainer learns."""
import numpy as np

from src.mlp import MLP, train


def numerical_gradients(net: MLP, x, y, eps: float = 1e-6):
    grads = []
    for k, (w, b) in enumerate(net.layers):
        pair = []
        for p in (w, b):
            g = np.zeros_like(p)
            for idx in np.ndindex(p.shape):
                old = p[idx]
                p[idx] = old + eps
                plus = net.loss(x, y)
                p[idx] = old - eps
                minus = net.loss(x, y)
                p[idx] = old
                g[idx] = (plus - minus) / (2 * eps)  # central difference
            pair.append(g)
        grads.append(tuple(pair))
    return grads


def test_backprop_matches_finite_differences() -> None:
    rng = np.random.default_rng(0)
    for hidden in (5, 0):  # MLP and linear model
        net = MLP.create(4, hidden, 3, seed=1)
        x, y = rng.normal(size=(7, 4)), rng.normal(size=(7, 3))
        for (dw, db), (nw, nb) in zip(net.gradients(x, y), numerical_gradients(net, x, y)):
            for a, n in ((dw, nw), (db, nb)):
                rel = np.abs(a - n).max() / max(np.abs(a).max() + np.abs(n).max(), 1e-12)
                assert rel < 1e-5, (hidden, rel)


def test_he_initialisation_and_fixed_seed() -> None:
    a, b = MLP.create(80, 64, 18, seed=3), MLP.create(80, 64, 18, seed=3)
    assert all(np.array_equal(p, q) for (p, _), (q, _) in zip(a.layers, b.layers))
    big = MLP.create(2000, 500, 1, seed=0)
    assert abs(big.layers[0][0].std() - np.sqrt(2 / 2000)) < 0.002  # He: std = sqrt(2 / fan_in)
    assert not big.layers[0][1].any()  # biases start at 0


def test_learns_a_linear_target_to_near_zero_loss() -> None:
    rng = np.random.default_rng(1)
    a, c = rng.normal(size=(5, 2)), rng.normal(size=2)
    x = rng.normal(size=(512, 5))
    xv = rng.normal(size=(128, 5))
    for hidden, lr, limit, epochs in ((0, 0.1, 1e-8, 600), (16, 0.05, 1e-3, 3000)):
        res = train(MLP.create(5, hidden, 2, seed=2), x, x @ a + c, xv, xv @ a + c,
                    learning_rate=lr, seed=2, max_epochs=epochs)
        assert res.best_val_loss < limit, (hidden, res.best_val_loss)


def test_early_stopping_keeps_the_best_epoch() -> None:
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(40, 10)), rng.normal(size=(40, 1))  # pure noise: overfits quickly
    xv, yv = rng.normal(size=(40, 10)), rng.normal(size=(40, 1))
    res = train(MLP.create(10, 64, 1, seed=0), x, y, xv, yv, learning_rate=0.05, seed=0, patience=5)
    losses = [v for _, _, v in res.history]
    assert res.best_epoch == 1 + int(np.argmin(losses))
    assert len(res.history) == res.best_epoch + 5  # stopped after 5 epochs without improvement
    assert abs(res.model.loss(xv, yv) - min(losses)) < 1e-12  # the BEST weights were kept


def test_training_is_deterministic_for_a_fixed_seed() -> None:
    rng = np.random.default_rng(6)
    x, y = rng.normal(size=(100, 8)), rng.normal(size=(100, 3))
    runs = [train(MLP.create(8, 16, 3, seed=11), x, y, x, y, learning_rate=0.01, seed=11, max_epochs=20)
            for _ in range(2)]
    assert runs[0].history == runs[1].history
    assert all(np.array_equal(a, b) for (a, _), (b, _) in zip(runs[0].model.layers, runs[1].model.layers))
