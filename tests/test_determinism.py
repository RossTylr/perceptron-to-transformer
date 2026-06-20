from perceptron_to_transformer import tasks
from perceptron_to_transformer.determinism import sentinel


def test_ladder_is_deterministic():
    for name, fn in tasks.LADDER.items():
        report = sentinel(fn)
        assert report["deterministic"], f"{name} is not deterministic"
