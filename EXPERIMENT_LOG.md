# EXPERIMENT_LOG.md - perceptron-to-transformer

Append-only. One entry per gate, written *after* the gate passes.
Format: `## [YYYY-MM-DD] Sx - title`, then result lines.

## [2026-06-19] S0 - thread + spine + determinism sentinel
- seed: 42
- library gate: `pytest` 4 passed (determinism sentinel + task-ladder shape/rule)
- notebook gate: `nbconvert --execute 00_the_thread.ipynb` clean (9958 bytes)
- determinism: 4/4 ladder rungs reproduce (SHA-256 match, double-run)
- slice LOC: tasks.py ~50, determinism.py ~35 + exposition notebook
- MAAFI: deferred to pre-S1 gate (no model yet; spine only)
- next: S1 McCulloch-Pitts -> tests H1 (no learning rule, structural)

## [2026-06-19] S1-S7 + capstone - the full relay (notebooks + from-scratch models)
- seed: 42 throughout; pure numpy (no torch); matplotlib 3.10 visuals
- library: `moirai/models.py` (McCullochPitts, Perceptron, MLP, RNN, LSTM,
  constructed attention, scaling_curve) + `moirai/viz.py` (Minard helpers)
- gradient checks (analytic vs numerical): MLP ~1e-8, RNN ~7e-10, LSTM ~4e-8 -> PASS
- notebook gate: nbconvert --execute clean for 01-07 + 99 (timeout 600-900s; S4 heaviest)
- pre-registered hypotheses (all verified in-notebook):
  - H1 McCulloch-Pitts has no learning rule (structural)            -> PASS
  - H2 perceptron XOR acc 0.25 <= 0.75                              -> PASS
  - H3 MLP XOR acc 1.00 >= 0.99                                     -> PASS
  - H4 RNN recall corr(gap,acc) = -0.74 < 0; LSTM preserves signal  -> PASS
  - H5 constructed attention recall flat = 1.00 across gaps         -> PASS
  - H6 scaling val-loss monotonically non-increasing in width       -> PASS
- S7 frontier is concept-only (MoE / SSM cost / agent loop schematics; 2026 prose)
- capstone: Minard genealogy band (height=Axis A, width=scale, colour=Axis C)
- added task: tasks.markov (order-2 fixed random map) for the scaling rung

## [2026-06-19] rename - Pj-MOIRAI -> perceptron-to-transformer
- repo renamed; import package `moirai` -> `p2t` (hyphens illegal in module names)
- distribution name set to "perceptron-to-transformer"; figure titles re-rendered
- earlier entries above retain the old `moirai/` paths by design (append-only)
- regression: pytest re-run, all 9 notebooks re-executed clean under the new name

## [2026-06-19] rename - import package p2t -> perceptron_to_transformer
- prior entry retained verbatim (append-only); package dir p2t/ -> perceptron_to_transformer/
- self-documenting import preferred over the opaque initialism for a teaching repo
- distribution name unchanged ("perceptron-to-transformer"); figure titles already hyphenated form

## [2026-06-20] verify - full gate re-run on a fresh environment
- env: python 3.12 / numpy 1.26.4 / matplotlib 3.10.8 / nbconvert 7.10.0 / pytest 9.0.2 / jupytext 1.19.3
- library gate: `pytest -q` 8 passed (tasks, determinism sentinel, MLP+RNN grad-checks, constructed-attention recall)
- grad-checks (analytic vs numerical): MLP 1.3e-8, RNN 8.9e-10, LSTM 4.3e-8 -> PASS
- notebook gate: nbconvert --execute --inplace clean for all 9 (kernel python3, timeout 900s; S4 + S6 heaviest)
- hypothesis cells: H1 (structural, no learning) / H2 0.25<=0.75 / H3 1.00>=0.99 / H4 corr=-0.74<0 / H5 min 1.00>=0.99 flat / H6 monotone non-increasing -> all PASS
- determinism gate: 4/4 ladder rungs reproduce (double-run SHA-256 match at seed=42)
- no source changes; prior entries retained verbatim (append-only)

## [2026-06-20] docs - teaching-expansion prose pass across all 9 notebooks
- scope: markdown-only additions to the jupytext `.py` sources (00-07 + 99); no
  code, seeds, hypotheses, or printed assertions touched (+314 lines of prose, .py)
- intent: front-loaded triple-register intros were strong, but cells between code
  were bare `##` titles - added per-output interpretation, jargon glosses, and one
  worked numeric example / mini-derivation per rung (user-requested "full teaching
  expansion, evenly")
- highlights: 01 why XOR caps at 0.75 (3-of-4 line); 02 perceptron update walked +
  oscillation; 03 chain-rule sketch + "lift into hidden space"; 04 sensitivity arrays
  read as geometric decay, Jacobian/spectral-radius/CEC glosses; 05 Q/K/V + worked
  softmax + heatmap-reading guide; 06 power-law-on-log-x reading; 07 schematic-reading
  captions + RLVR gloss; 99 Minard band-reading guide
- regen: `jupytext --to ipynb notebooks/*.py` (sync is a no-op - .ipynb carry no
  pairing metadata), then `nbconvert --execute --inplace` all 9
- notebook gate: all 9 execute clean, zero errors/tracebacks
- hypothesis cells unchanged and still green: H1-H6 -> all PASS (prose-only change)
- library guard: `pytest -q` 8 passed; determinism unaffected (no generator touched)
- env: python 3.12 (/opt/anaconda3) / numpy 1.26.4 / nbconvert 7.10.0 / jupytext 1.19.3
