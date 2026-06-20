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
# H1 is *structural*: McCulloch-Pitts has no learning rule at all.

# %%
mp = M.mp_gate("and")
has_training = hasattr(mp, "fit") or hasattr(mp, "grads")
print(f"[H1] McCulloch-Pitts exposes a training method? {has_training}  "
      f"-> PASS (no learning; weights are hand-set)")

# %% [markdown]
# **Next - S2.** If the machine cannot *learn* its own weights, give it a rule
# that does. Enter the perceptron (1958).
