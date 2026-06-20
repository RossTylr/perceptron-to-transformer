import numpy as np
from perceptron_to_transformer import tasks


def test_xor_target():
    X, y = tasks.xor()
    assert X.shape == (4, 2)
    assert y.astype(int).tolist() == [0, 1, 1, 0]


def test_recall_target_is_past_token():
    X, y = tasks.recall(n_seq=8, length=10, gap=3)
    assert np.array_equal(y, X[:, -4])


def test_next_token_rule():
    X, y = tasks.next_token(n_seq=4, length=6, vocab=8)
    # target at t equals (input at t + 1) mod vocab
    assert np.array_equal(y, (X + 1) % 8)


def test_markov_is_deterministic_map():
    X1, y1 = tasks.markov(n_seq=200, order=2, vocab=10, seed=42)
    X2, y2 = tasks.markov(n_seq=200, order=2, vocab=10, seed=42)
    assert X1.shape == (200, 2) and y1.shape == (200,)
    assert np.array_equal(y1, y2)            # same seed -> same map + samples
