# %% [markdown]
# # 03 - The backprop MLP (1986): bending the boundary
#
# > Relay position: **depth + the chain rule**. Tests **H3**.
#
# **Plain.** Stack a hidden layer between input and output and let the network
# adjust *all* the weights by tracing each mistake backwards to the knobs that
# caused it. Now the decision boundary can curve - and XOR, the wall that stopped
# the perceptron, falls immediately.
#
# **Dev.** `MLP` is a 2-layer net (tanh hidden, softmax output) with a hand-written
# backward pass, trained with a tiny Adam. The gradients are checked numerically
# in `models.selfcheck()`.
#
# **Technical.** A hidden layer with a non-linearity makes the model a *universal
# approximator*; backpropagation is just reverse-mode differentiation of the loss
# w.r.t. every weight. XOR becomes trivially separable once the input is lifted
# into hidden space. The remaining limitation: the model sees a fixed-size vector
# with no notion of *order* or *sequence*.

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
# ## Train an MLP on XOR
#
# **What "lift into hidden space" means.** The perceptron failed because XOR's two
# fire-corners sit on opposite diagonals - unreachable by one line in the original
# 2-D input. The hidden layer's job is to *re-draw the space*. Each hidden unit is
# its own little threshold line (`tanh(W x + b)`); together they bend and fold the
# unit square so that, in the new coordinate system the hidden units define, the
# two fire-corners end up on the *same* side of a single output line. The output
# layer then draws that now-easy line. Depth does not add a smarter line - it adds
# a *change of coordinates* that makes a straight line sufficient again.
#
# **Backprop in one breath (the chain rule).** Training needs to know how much each
# of the many weights is to blame for the final error. Backpropagation answers this
# by applying the chain rule from calculus, walking the blame *backwards*:
# `d(loss)/d(weight)` = how the loss reacts to the output, times how the output
# reacts to the hidden activations, times how those react to the weight. Each layer
# multiplies in its local derivative and passes the running product back one stage.
# "Reverse-mode differentiation" is just the efficient bookkeeping that computes all
# those products in a single backward sweep instead of re-deriving each weight from
# scratch. `models.selfcheck()` confirms this hand-written backward pass agrees with
# a brute-force numerical gradient, so the arithmetic below is trustworthy.

# %%
Xx, yx = tasks.xor(); yx = yx.astype(int)
mlp = M.MLP(n_in=2, n_hid=8, n_out=2, seed=42).fit(Xx, yx, epochs=500, lr=0.05)
print(f"XOR accuracy after training: {M.accuracy(mlp.predict(Xx), yx):.2f}")

# %%
fig = viz.curve({"cross-entropy loss": (range(1, len(mlp.history) + 1), mlp.history)},
                "epoch", "loss", "Backprop drives the loss down")
plt.show()

# %% [markdown]
# **Reading the loss curve.** Cross-entropy loss measures how surprised the model
# is by the correct label - high when it is confidently wrong, near zero when it is
# confidently right. The downward curve is backprop working: each epoch nudges every
# weight a little down the loss surface, and XOR is simple enough that the loss
# collapses to near zero within a few hundred epochs. Contrast notebook 02, where
# the perceptron's accuracy *oscillated* forever - here the loss descends smoothly
# to a genuine solution because one exists in this richer (hidden-layer) model class.

# %% [markdown]
# ## The boundary now curves
# Compare a (stuck) perceptron with the trained MLP on the same four points.
# *Gloss - "universal approximator".* The reason the curve can take essentially any
# shape: a network with one hidden layer and a non-linearity can approximate *any*
# continuous decision boundary to arbitrary precision, given enough hidden units.
# XOR needs only a couple. The straight-line perceptron was a strict special case
# (zero hidden units); adding the hidden layer is what unlocks the curvature you see
# in the right-hand panel.

# %%
per = M.Perceptron(2, seed=42).fit(Xx, yx, epochs=60)
fig = viz.decision_boundary([per, mlp], Xx, yx,
                            ["Perceptron (linear)", "MLP (curved)"],
                            "A hidden layer bends space - XOR solved")
plt.show()

# %% [markdown]
# ## Hypothesis check - H3

# %%
acc = M.accuracy(mlp.predict(Xx), yx)
print(f"[H3] MLP XOR accuracy {acc:.2f} >= 0.99  -> {'PASS' if acc >= 0.99 else 'FAIL'}")

# %% [markdown]
# **Next - S4.** Feed the network a *sequence* where the answer depends on order
# and on something seen many steps ago. A fixed-width MLP has nowhere to put that
# memory. Recurrence (1986/97) does.
