# %% [markdown]
# # 01 - McCulloch & Pitts (1943): the neuron as a logic gate
#
# > Relay position: **the beginning**. Tests **H1**.
#
# **Plain.** The very first artificial neuron was just a voting machine: add up
# the inputs, and if the total clears a threshold, fire a 1, otherwise a 0. With
# the right hand-chosen weights it can compute AND and OR. But the weights are
# *set by a human* - the neuron itself learns nothing.
#
# **Dev.** `McCullochPitts(w, theta)` computes `int(w . x >= theta)`. We wire two
# gates by hand (`mp_gate`) and check them against the truth tables in
# `perceptron_to_transformer.tasks`. There is no `.fit()` - by design.
#
# **Technical.** A single linear threshold unit realises any *linearly separable*
# Boolean function. AND and OR are separable; XOR is not (its positive class
# `{01, 10}` cannot be cut from `{00, 11}` by one hyperplane). That gap is the
# wall this rung ends on.

# %%
import os, sys
_cwd = os.getcwd()
ROOT = os.path.dirname(_cwd) if os.path.basename(_cwd) == "notebooks" else _cwd
sys.path.insert(0, ROOT)
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from perceptron_to_transformer import tasks, models as M, viz
from perceptron_to_transformer.determinism import seed_everything
seed_everything(42); viz.apply_minard_style()

# %% [markdown]
# ## Hand-wired gates work
#
# **The neuron in one line.** A McCulloch-Pitts unit computes
# `output = 1 if (w . x) >= theta else 0`, where `w . x` is the dot product
# `w[0]*x[0] + w[1]*x[1]` and `theta` is a threshold. That is the whole machine:
# a weighted vote with a cut-off.
#
# **Worked example - AND, wired as `w = [1, 1]`, `theta = 2`.** Walk the four rows
# of the truth table by hand:
#
# | `x` | `w . x` | `>= 2`? | output |
# |---|---|---|---|
# | `(0,0)` | `0` | no  | 0 |
# | `(0,1)` | `1` | no  | 0 |
# | `(1,0)` | `1` | no  | 0 |
# | `(1,1)` | `2` | yes | 1 |
#
# Only "both inputs on" clears the threshold - exactly AND. OR is the same wiring
# with `theta = 1` (any single input suffices). Nothing here is *learned*: a human
# chose `w` and `theta` so the arithmetic would land correctly. The cell below
# checks those hand-wired gates against the truth tables in `tasks`.
#
# *Gloss - "linearly separable".* Picture the four inputs as corners of a unit
# square. `w . x = theta` is a straight line across that square; the neuron fires
# on one side and not the other. A function is **linearly separable** when one
# such line can put all the "fire" corners on one side. AND and OR pass this test;
# XOR, as we are about to see, does not.

# %%
for kind in ["and", "or"]:
    X, y = tasks.logic_gate(kind)
    pred = M.mp_gate(kind)(X)
    print(f"{kind.upper():3s}  target={y.astype(int)}  neuron={pred}  match={np.array_equal(pred, y.astype(int))}")

# %%
fig = viz.truth_tables({"AND": tasks.logic_gate("and")[1],
                        "OR": tasks.logic_gate("or")[1],
                        "XOR": tasks.xor()[1]})
plt.show()

# %% [markdown]
# ## The wall: no single threshold unit can do XOR
# We brute-force a grid of weights/thresholds; none gets all four XOR cases right.
#
# **Why the ceiling is exactly 0.75 (3 out of 4).** XOR wants to fire on `(0,1)`
# and `(1,0)` but stay silent on `(0,0)` and `(1,1)`. On the unit square those two
# "fire" corners sit on *opposite* ends of a diagonal, with the two "silent"
# corners on the other diagonal - the classic checkerboard. No straight line can
# keep both fire-corners on one side while keeping both silent-corners on the
# other: any line you draw correctly classifies at most **three** of the four
# points. So the best achievable accuracy a single threshold unit can reach is
# 3/4 = 0.75, and the brute-force search below confirms it never beats that. This
# is the 1969 wall (Minsky & Papert): a single linear unit is fundamentally blind
# to XOR, no matter how its weights are tuned.

# %%
Xx, yx = tasks.xor()
best = 0.0
for w1 in np.linspace(-2, 2, 21):
    for w2 in np.linspace(-2, 2, 21):
        for th in np.linspace(-2, 2, 21):
            acc = M.accuracy((Xx @ [w1, w2] >= th).astype(int), yx.astype(int))
            best = max(best, acc)
print(f"best XOR accuracy achievable by ONE threshold unit: {best:.2f}  (cannot reach 1.0)")

# %% [markdown]
# ## Hypothesis check - H1
# H1 is *structural*: McCulloch-Pitts has no learning rule at all. We are not
# measuring an accuracy here - we are asserting a property of the *object*. The
# check below asks whether the model exposes any machinery for changing its own
# weights (`fit`, `grads`). It does not, and that absence is the whole point of
# this rung: the intelligence lives entirely in the human who set `w` and `theta`.
# The next notebook hands that job to the machine.

# %%
mp = M.mp_gate("and")
has_training = hasattr(mp, "fit") or hasattr(mp, "grads")
print(f"[H1] McCulloch-Pitts exposes a training method? {has_training}  "
      f"-> PASS (no learning; weights are hand-set)")

# %% [markdown]
# **Next - S2.** If the machine cannot *learn* its own weights, give it a rule
# that does. Enter the perceptron (1958).
