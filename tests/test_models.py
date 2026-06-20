import numpy as np
from perceptron_to_transformer import tasks, models as M


def test_mlp_gradient_is_correct():
    X, y = tasks.xor(); y = y.astype(int)
    ok, worst = M._grad_check(M.MLP(2, 8, 2), X, y, ["W1", "b1", "W2", "b2"])
    assert ok, f"MLP grad-check failed (worst rel err {worst})"


def test_rnn_gradient_is_correct():
    rng = np.random.default_rng(1)
    X = rng.integers(1, 6, size=(16, 6)); y = X[:, -3]
    ok, worst = M._grad_check(M.RNN(6, 12), X, y, ["Wxh", "Whh", "bh", "Why", "by"])
    assert ok, f"RNN grad-check failed (worst rel err {worst})"


def test_constructed_attention_solves_recall():
    for gap in (2, 20, 40):
        X, y = tasks.recall(n_seq=200, length=50, gap=gap, vocab=10, seed=42)
        pred, A = M.constructed_attention(X, gap)
        assert M.accuracy(pred, y) >= 0.99   # gap-invariant copy
        assert A.shape == (50, 50)
