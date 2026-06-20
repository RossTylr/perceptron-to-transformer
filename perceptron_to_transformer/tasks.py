"""perceptron_to_transformer.tasks - the single task ladder threaded through the whole lineage.

Plain:      four toy problems of rising difficulty; every architecture in the
            repo is tested on the SAME ladder, so inheritance is visible.
Dev:        pure-numpy generators, all seeded; each returns (X, y) arrays.
Technical:  rungs are chosen so each exposes the *wall* that motivates the next
            model: logic (no learning) -> xor (linear separability) ->
            recall (order/memory) -> next-token (sequence modelling).
"""
from __future__ import annotations
import numpy as np

SEED = 42

# Rung 1 - logic gates: solvable by a hand-wired 1943 threshold unit.
def logic_gate(kind: str = "and"):
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    table = {"and": [0, 0, 0, 1], "or": [0, 1, 1, 1], "xor": [0, 1, 1, 0]}
    y = np.array(table[kind], dtype=float)
    return X, y

# Rung 2 - XOR: the 1969 wall; not linearly separable.
def xor():
    return logic_gate("xor")

# Rung 3 - delayed recall: target = the token that appeared `gap` steps before
# the end. Exposes memory/order; an RNN decays as `gap` grows, attention holds.
def recall(n_seq: int = 512, length: int = 12, gap: int = 4,
           vocab: int = 6, seed: int = SEED):
    rng = np.random.default_rng(seed)
    X = rng.integers(1, vocab, size=(n_seq, length))
    y = X[:, -gap - 1]
    return X, y

# Rung 4 - toy next-token: a tiny grammar (next = prev+1 mod vocab); predict the
# following symbol. The objective that scales into the LLM era from 2018.
def next_token(n_seq: int = 512, length: int = 16, vocab: int = 8,
               seed: int = SEED):
    rng = np.random.default_rng(seed)
    seqs = np.zeros((n_seq, length), dtype=int)
    seqs[:, 0] = rng.integers(0, vocab, size=n_seq)
    for t in range(1, length):
        seqs[:, t] = (seqs[:, t - 1] + 1) % vocab
    return seqs[:, :-1], seqs[:, 1:]

# Scaling rung - a HARDER next-token task: target = f(last `order` tokens) for a
# fixed random map. Capacity (model width) governs how well f is fit -> a toy
# scaling law. Kept separate from the simple `next_token` above.
def markov(n_seq: int = 2000, order: int = 2, vocab: int = 10, seed: int = SEED):
    rng = np.random.default_rng(seed)
    table = rng.integers(0, vocab, size=(vocab,) * order)  # context -> next token
    ctx = rng.integers(0, vocab, size=(n_seq, order))
    nxt = table[tuple(ctx[:, k] for k in range(order))]
    return ctx, nxt

LADDER = {
    "1_logic": logic_gate,
    "2_xor": xor,
    "3_recall": recall,
    "4_next_token": next_token,
}
