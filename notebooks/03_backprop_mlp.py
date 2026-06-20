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

# %%
Xx, yx = tasks.xor(); yx = yx.astype(int)
mlp = M.MLP(n_in=2, n_hid=8, n_out=2, seed=42).fit(Xx, yx, epochs=500, lr=0.05)
print(f"XOR accuracy after training: {M.accuracy(mlp.predict(Xx), yx):.2f}")

# %%
fig = viz.curve({"cross-entropy loss": (range(1, len(mlp.history) + 1), mlp.history)},
                "epoch", "loss", "Backprop drives the loss down")
plt.show()

# %% [markdown]
# ## The boundary now curves
# Compare a (stuck) perceptron with the trained MLP on the same four points.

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
