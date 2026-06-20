# BUILD_PROMPT.md — perceptron-to-transformer

Reproducible build specification (PRD) for an autonomous coding agent (Claude
Code). Hand the section below to a fresh agent and it will reconstruct this repo
from nothing under RAIE v3. Everything after the rule is the prompt.

---

You are building **`perceptron-to-transformer`**: a runnable, pedagogical
genealogy of neural-network architectures from McCulloch-Pitts (1943) to the
2026 reasoning/agentic frontier. Re-implement each ancestor of the transformer
**from scratch in numpy** so the *inheritance* is demonstrated, not asserted.

## Mission
**Thesis (one sentence):** across ~80 years, computation becomes progressively
more *data-dependent* — weights go hand-set → learned → input-conditioned
(attention) → input-conditioned routing (MoE) → input-conditioned compute
(reasoning).

**Connective device — the relay of failures:** introduce each architecture at
the exact task where its predecessor hits a wall. The wall is the narrative
engine. Each notebook ends by demonstrating its own wall.

## Operating discipline (RAIE v3) — non-negotiable
- `seed = 42` everywhere; nothing passes a gate without deterministic reproduction.
- **Vertical slices S0→S7 (+capstone), ~50–100 LOC per iteration.** Build order
  inside a slice is always **code → verify the metric in a shell harness →
  notebook**. Never write a notebook around an unverified result.
- **Pre-register hypotheses before writing model code** (in `evals/relay.yaml`).
  A gate may falsify one; report it as-is — pre-registration is the point.
- **MAAFI adversarial pass before each gate** (Forward / Backward / Cross /
  Red Team / Arbiter).
- **Determinism sentinel = sensors-not-actuators:** double-run + SHA-256 compare;
  it *reports*, it never mutates or silently "fixes" anything.
- **`EXPERIMENT_LOG.md` is append-only:** exactly one entry per gate, written
  *after* the gate passes. Never rewrite history — on a rename, append a rename
  entry; leave prior entries (and their stale paths) verbatim.
- **Pure numpy. No torch.** From-scratch is the pedagogy, and the sandbox network
  blocks `download.pytorch.org`. Hand-write every backward pass and
  **grad-check it numerically (~1e-8) before trusting it.**
- Notebooks authored as **jupytext percent `.py`** (the source of truth);
  **`nbconvert --execute` is the execution gate**. `conftest.py` injects repo ROOT
  on `sys.path`; all paths ROOT-relative.
- **Feynman triple-register** in every notebook: Plain · Dev · Technical.
  **Minard-style** matplotlib throughout, via one shared `viz` palette.
- **Human confirmation at every phase boundary** (skip only when run headless
  under a cost cap).

## Naming
Repo / distribution name: `perceptron-to-transformer`. Import package:
`perceptron_to_transformer` (hyphens are illegal in module names; a
distribution-name ≠ import-name split is idiomatic — cf. scikit-learn/sklearn).

## Layout
```
perceptron-to-transformer/
  perceptron_to_transformer/   __init__ · tasks · determinism · models · viz
  notebooks/    00_the_thread · 01..07 rungs · 99_capstone_minard  (.py + paired .ipynb)
  evals/relay.yaml             pre-registered H1..H6
  tests/                       test_tasks · test_determinism · test_models
  conftest.py · pyproject.toml · README.md · CLAUDE.md · EXPERIMENT_LOG.md
```

## The three axes (tag every rung; the capstone plots all three)
- **A — dynamicisation:** fixed → learned → input-conditioned weights → routing → compute.
- **B — memory ↔ parallelism:** none → recurrence → gating → attention O(n²) → linear-time SSM.
- **C — objective:** logic-by-hand → error → next-token → preference → verifiable reward.

## The relay + pre-registered hypotheses
| Slice | Year | Model | Wall it ends on | Hypothesis (metric) |
|---|---|---|---|---|
| S0 | — | task-ladder spine + sentinel | — | determinism: 4/4 rungs reproduce |
| S1 | 1943 | McCulloch-Pitts | no learning rule | **H1** structural: no training loop exists |
| S2 | 1958 | Hebb → Perceptron | XOR | **H2** xor_acc ≤ 0.75 |
| S3 | 1986 | Backprop MLP | order / sequence | **H3** xor_acc ≥ 0.99 |
| S4 | 1997 | RNN / LSTM | long-range, sequential | **H4** corr(gap, RNN recall) < 0; LSTM preserves |
| S5 | 2017 | Attention / Transformer | O(n²) | **H5** attention recall flat ≥ 0.99 across gaps |
| S6 | 2018–20 | Pretrain + scaling | plausible ≠ useful | **H6** val loss monotone non-increasing in width |
| S7 | 2022–26 | MoE / SSM / reasoning / agents | (frontier) | concept only — open questions, no hypothesis |
| 99 | — | capstone Minard | — | one figure: A = height, scale = width, C = colour |

## Per-slice contract (deliverable + gate)
- **S0** — `tasks.py` (ladder: `logic_gate`, `xor`, `recall`, `next_token`, plus
  `markov` for S6), `determinism.py` (`seed_everything` + report-only `sentinel`),
  `00_the_thread.ipynb` (thesis, axes, ladder demo, sentinel run). Gate: pytest
  determinism + nbconvert clean.
- **S1** — `McCullochPitts` + `mp_gate` (hand weights); brute-force shows one unit
  cannot do XOR; truth-table panels. Gate: **H1**.
- **S2** — `Perceptron` (perceptron rule); AND converges, XOR stalls; decision
  boundaries + learning curves. Gate: **H2**.
- **S3** — `MLP` (1 hidden, tanh, softmax, hand backprop + tiny Adam); curved
  boundary solves XOR; loss curve. Gate: grad-check + **H3**.
- **S4** — `RNN` (BPTT) trained per gap → decay curve; forward-only
  `sensitivity_vs_length` contrasts contractive RNN vs forget≈1 LSTM. Gate:
  grad-check (RNN, LSTM) + **H4**.
- **S5** — `constructed_attention` (a legible single head that copies the token
  `gap` steps before the end); attention heatmap + flat recall vs S4. Gate: **H5**.
- **S6** — `scaling_curve`: MLPs of rising width on the order-2 `markov` map →
  val-loss-vs-width (toy scaling law). Gate: **H6**.
- **S7** — `viz.moe_schematic` + `cost_complexity` + `agent_loop`; 2026 prose;
  map to A/B/C; open questions, not a hypothesis. Gate: nbconvert clean.
- **99** — `viz.capstone_minard` (flowing band, 1943→2026); three-axis summary
  table; optional FAER-MIL / MNEMOSYNE bridge note. Gate: nbconvert clean.

## Gate definitions
- **Library gate** — `pytest -q`: numerical grad-checks (MLP/RNN/LSTM ~1e-8),
  task invariants (recall target = `X[:, -gap-1]`; markov deterministic;
  constructed attention ≥ 0.99), determinism sentinel.
- **Notebook gate** — `jupyter nbconvert --to notebook --execute --inplace` clean
  for all nine; every "## Hypothesis check" cell prints `-> PASS`.
- **Determinism gate** — double-run SHA-256 of each ladder rung matches at seed=42.

## Known traps (the agent WILL hit these — pre-empt them)
- Shell is `/bin/sh` (dash): **no brace expansion** — `mkdir` each dir explicitly;
  no `time` builtin.
- `pip install … --break-system-packages`. Network allows pypi / files.pythonhosted
  (numpy, matplotlib, jupytext, nbconvert, ipykernel, pytest) but **NOT**
  download.pytorch.org.
- **nbconvert runs the kernel with cwd = `notebooks/`.** The notebook bootstrap
  must resolve ROOT: `ROOT = dirname(cwd) if basename(cwd)=='notebooks' else cwd;
  sys.path.insert(0, ROOT)`. Then `%matplotlib inline` and `plt.show()` per figure
  so outputs embed.
- **H4 needs long sequences.** At length≈12 a vanilla RNN solves recall at *every*
  gap → zero variance → `corr=nan`. Use length≈50, vocab≈10, gaps `[2,10,20,30,40]`.
- **Sensitivity needs canonical regimes**, or it shows the opposite story: scale
  RNN `Whh` to spectral radius ≈0.8 (contractive → vanishes); set the LSTM
  forget-gate bias ≈5 (forget≈0.99 → preserves). An untrained RNN otherwise
  *explodes*, and a moderate-forget LSTM *decays*.
- **S5 attention is constructed, not trained** — a hand-built copy head keeps the
  mechanism legible and dodges fragile attention BPTT. Frame it honestly as the
  pattern a trained head discovers.
- **H6 needs a hard task.** The "+1 mod V" grammar is solved at width 2 (flat
  curve). Use an order-2 random map (`tasks.markov`) so capacity matters.
- **Raise the nbconvert timeout** (≥600s; 900s for S4 — five RNN trainings on
  length-50 sequences).

## Acceptance (definition of done)
All five modules + nine notebooks present; `pytest` green; all nine `.ipynb`
execute clean under `nbconvert` at seed=42; H1–H6 each print PASS; the capstone
figure renders; `EXPERIMENT_LOG.md` has one entry per gate; README/CLAUDE roadmap
fully checked.

## First action
Restate the plan and the slice order, then build **S0 only**, run its gates,
append the log entry, and stop for confirmation before S1 — unless running
headless under a cost cap, in which case proceed slice-by-slice, gating and
logging each, and stop at the first red gate.
