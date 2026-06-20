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

# %%
fig = viz.curve({"AND accuracy": (range(1, len(p_and.history) + 1), p_and.history),
                 "XOR accuracy": (range(1, len(p_xor.history) + 1), p_xor.history)},
                "epoch", "training accuracy", "Learning curves - XOR never converges")
plt.show()

# %% [markdown]
# ## Hypothesis check - H2

# %%
acc = p_xor.history[-1]
print(f"[H2] Perceptron XOR accuracy {acc:.2f} <= 0.75  -> {'PASS' if acc <= 0.75 else 'FAIL'}")

# %% [markdown]
# **Next - S3.** The boundary has to *bend*. A hidden layer plus backprop will
# bend it (1986).
