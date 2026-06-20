# perceptron-to-transformer

**The genealogy of neural computation, 1943 -> 2026 - as one runnable relay.**

One thread, told three ways: across 80 years, computation becomes steadily more
*data-dependent* - weights go from hand-set -> learned -> computed-from-the-input
(attention) -> routing-from-the-input (MoE) -> compute-from-the-input (reasoning).

Every architecture is introduced at the exact task where its predecessor hits a
wall. That relay of failures is the connective tissue.

## The relay
| Slice | Year | Model | Walls at | Tests |
|---|---|---|---|---|
| S1 | 1943 | McCulloch-Pitts | no learning rule | H1 |
| S2 | 1949/58 | Hebb -> Perceptron | XOR | H2 |
| S3 | 1986 | Backprop MLP | sequences / order | H3 |
| S4 | 1997 | RNN / LSTM | long range, sequential | H4 |
| S5 | 2014/17 | Attention / Transformer | O(n^2) | H5 |
| S6 | 2018-20 | Pretrain + scaling | plausible != useful | H6 |
| S7 | 2022-26 | Align -> reason, MoE/SSM, agents | (frontier) | - |

## The three axes (every rung is tagged against these)
- **A - dynamicisation:** fixed -> learned -> input-conditioned weights -> routing -> compute
- **B - memory vs parallelism:** none -> recurrence -> gating -> attention (O(n^2)) -> linear-time SSM
- **C - objective:** logic-by-hand -> error -> next-token -> human preference -> verifiable reward

## Quickstart
```bash
pip install -e ".[notebooks,dev]"
pytest -q                                   # library + determinism gate
jupytext --to ipynb notebooks/00_the_thread.py
jupyter nbconvert --to notebook --execute --inplace notebooks/00_the_thread.ipynb
```

## Status
**Complete: S0-S7 + capstone.** All nine notebooks execute clean under `nbconvert`
(`seed=42`), every pre-registered hypothesis (H1-H6) verifies in-notebook, and all
from-scratch gradients are numerically checked. Start at `notebooks/00_the_thread.ipynb`
and read the rungs in order; `notebooks/99_capstone_minard.ipynb` is the synthesis.

## Licence

MIT - see [LICENSE](LICENSE).
