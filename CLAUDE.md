# CLAUDE.md - perceptron-to-transformer

> The genealogy of neural computation, 1943 -> 2026, as one runnable relay.
> Working title (the Fates spin / measure / cut a single thread). Rename to taste.

## Thesis (what the repo exists to demonstrate)
Across 80 years, **computation becomes progressively more data-dependent**:
hand-set weights -> learned weights -> input-conditioned weights (attention) ->
input-conditioned routing (MoE) -> input-conditioned compute (reasoning).

The connective device is a **relay of failures**: each architecture is
introduced at the exact rung where its predecessor hits a wall.

## Engineering discipline (RAIE v3)
- `seed = 42` everywhere; nothing merges without it.
- **Vertical slices** S0-S7; ~50-100 LOC per iteration.
- **MAAFI** adversarial pass before every gate (Forward, Backward, Cross, Red, Arbiter).
- **Determinism sentinel**: double-run + SHA-256 compare; *sensors-not-actuators*
  (it reports, it never mutates).
- `EXPERIMENT_LOG.md` is **append-only**; one entry per gate, written post-gate.
- Pre-registered hypotheses live in `evals/relay.yaml` (written *before* the run).
- ROOT-relative paths; `conftest.py` injects `sys.path`.
- Notebooks authored as **jupytext percent** `.py`; **nbconvert --execute** is the gate.
- **Feynman triple-register** (plain / dev / technical) in every notebook.
- **Human confirmation at every phase boundary.**

## The three axes (tag every rung; capstone plots all three)
A - dynamicisation   B - memory vs parallelism   C - objective

## Roadmap
- [x] S0  thread + task-ladder spine + determinism sentinel
- [x] S1  McCulloch-Pitts (H1 PASS)        - [x] S2  Hebb -> Perceptron (H2 PASS)
- [x] S3  Backprop MLP (H3 PASS)           - [x] S4  RNN / LSTM (H4 PASS)
- [x] S5  Attention / Transformer (H5 PASS) - [x] S6  Pretrain + scaling (H6 PASS)
- [x] S7  Frontier 2026 (concept) + [x] capstone Minard

## Layout
`perceptron_to_transformer/` spine (tasks, determinism, models, viz) · `notebooks/` the relay
(00 thread, 01-07 rungs, 99 capstone) · `evals/relay.yaml` pre-registration ·
`tests/` · `EXPERIMENT_LOG.md`
