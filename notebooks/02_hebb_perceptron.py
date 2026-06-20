# %% [markdown]
# # 02 - Hebb (1949) & Rosenblatt's Perceptron (1958): learning a boundary
#
# > Relay position: **first learning rule**. Tests **H2**.
#
# **Plain.** Hebb's idea - "cells that fire together wire together" - made
# learning local: strengthen a connection when both ends are active. Rosenblatt
# turned that into a recipe that *trains itself*: show it examples, and every
# time it guesses wrong, nudge the weights toward the right answer. It learns AND
# perfectly. It cannot learn XOR - and it never will.
#
# **Dev.** `Perceptron` runs the classic update `w += lr * (y - y_hat) * x` over
# the data. We fit it on AND (converges) and on XOR (stalls), and draw the linear
# boundary each one finds.
#
# **Technical.** The perceptron convergence theorem guarantees a separating
# hyperplane *iff the data are linearly separable*. XOR is not, so training
# oscillates and accuracy is capped below 1. Depth is the missing ingredient.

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
# ## Train on AND (separable) and XOR (not)
#
# **The learning rule, walked once.** The perceptron update is
# `w += lr * (y - y_hat) * x`, applied one example at a time. Read the error term
# `(y - y_hat)`:
# - guess correct (`y_hat == y`) -> error is `0` -> `w` unchanged. Leave it alone.
# - should have fired but didn't (`y=1, y_hat=0`) -> error `+1` -> `w += lr * x`,
#   nudging the weights *toward* this input so the dot product grows next time.
# - fired but shouldn't have (`y=0, y_hat=1`) -> error `-1` -> `w -= lr * x`,
#   pushing the weights *away*.
#
# *Concrete step.* Start `w = [0, 0]`, `lr = 0.1`, and present AND's `(1,1) -> 1`.
# The unit computes `0` (wrong, should be 1), so `w += 0.1 * [1,1] = [0.1, 0.1]`.
# The boundary has shifted a hair toward classifying `(1,1)` as a 1. Repeat over
# the data and, *if a separating line exists*, the weights converge to one.
#
# *Gloss - Hebb's role.* "Cells that fire together wire together" is the older,
# unsupervised ancestor: strengthen `w[i]` in proportion to how often input `i`
# and the output are co-active. Rosenblatt's rule above is the *supervised*
# sharpening of that instinct - it only moves the weights when the output is
# **wrong**, and it knows which way to move because it has the label `y`.

# %%
Xa, ya = tasks.logic_gate("and"); ya = ya.astype(int)
Xx, yx = tasks.xor(); yx = yx.astype(int)
p_and = M.Perceptron(2, seed=42).fit(Xa, ya, epochs=60)
p_xor = M.Perceptron(2, seed=42).fit(Xx, yx, epochs=60)
print(f"AND  final accuracy = {p_and.history[-1]:.2f}")
print(f"XOR  final accuracy = {p_xor.history[-1]:.2f}")

# %%
fig = viz.decision_boundary([p_and, p_xor], Xx, yx,
                            ["Perceptron on AND -> solved", "Perceptron on XOR -> stuck"],
                            "One straight line: fine for AND, hopeless for XOR")
plt.show()

# %% [markdown]
# **Reading the two plots.** The decision-boundary panel shows the single straight
# line each perceptron settled on. For AND the line cleanly quarters off the lone
# `(1,1)` corner - solved. For XOR there is no good line to find, so the one shown
# is an arbitrary compromise that still mislabels a point. The learning curve below
# tells the same story over time: AND's accuracy climbs to 1.0 and *stays* there
# (the weights stop moving once every point is correct, because the error term is
# zero everywhere). XOR's accuracy never settles - it **oscillates**, because there
# is always at least one misclassified point still pushing the weights, and fixing
# it re-breaks another. The update rule has no stable resting place to converge to.

# %%
fig = viz.curve({"AND accuracy": (range(1, len(p_and.history) + 1), p_and.history),
                 "XOR accuracy": (range(1, len(p_xor.history) + 1), p_xor.history)},
                "epoch", "training accuracy", "Learning curves - XOR never converges")
plt.show()

# %% [markdown]
# ## Hypothesis check - H2
# *Gloss - the convergence theorem.* Rosenblatt proved the perceptron rule is
# guaranteed to find a separating line in a *finite* number of steps - but only
# **if one exists**. XOR is the standing counterexample: no line exists, so the
# theorem's premise fails and training runs forever without converging. H2 makes
# that concrete by asserting XOR accuracy stays at or below 0.75 (the same 3-of-4
# ceiling from notebook 01 - learning a single line cannot beat what the best
# hand-set line could already do).

# %%
acc = p_xor.history[-1]
print(f"[H2] Perceptron XOR accuracy {acc:.2f} <= 0.75  -> {'PASS' if acc <= 0.75 else 'FAIL'}")

# %% [markdown]
# **Next - S3.** The boundary has to *bend*. A hidden layer plus backprop will
# bend it (1986).
