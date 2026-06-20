# %% [markdown]
# # 06 - Pretraining & scaling (2018-2020): more is different
#
# > Relay position: **scale as a method**. Tests **H6**.
#
# **Plain.** Once one architecture (the Transformer) could swallow long context,
# the recipe became: train it to predict the next token on enormous text, then
# reuse it everywhere. The striking empirical finding was that simply making the
# model bigger *reliably* lowered its loss - capability scaled with size and data.
#
# **Dev.** We can show the *shape* of this on a toy: a fixed but hard rule maps the
# last two tokens to the next one (`tasks.markov`). We fit MLPs of increasing
# width and plot validation loss versus capacity - a miniature scaling curve.
#
# **Technical.** Next-token prediction is a self-supervised objective (Axis C):
# the label is just the following symbol, so unlimited unlabelled data becomes
# training signal. Empirical scaling laws relate loss to parameters/data/compute
# as smooth power laws. The wall this opens onto is not capability but *alignment*:
# a fluent next-token predictor is plausible, not necessarily useful, truthful, or
# safe - which motivates S7.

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
# ## The toy task: predict the next token from the last two
# A fixed random map of `(prev2, prev1) -> next` over a 10-symbol vocabulary.
#
# *Gloss - "self-supervised".* Notice the label `y` is just *the next symbol in the
# sequence* - it was already sitting in the data; nobody had to annotate it. That is
# the trick that made scale possible: any raw text is simultaneously the input (all
# tokens so far) and the answer key (the token that actually came next). Unlimited
# unlabelled text becomes unlimited training signal. Here we mimic that with a fixed
# random `(prev2, prev1) -> next` rule the model must reverse-engineer from examples.

# %%
X, y = tasks.markov(n_seq=2000, order=2, vocab=10, seed=42)
print("context (last 2 tokens):\n", X[:5])
print("next token:", y[:5])

# %% [markdown]
# ## Bigger models fit the rule better - a toy scaling law
#
# **How to read the curve (and what a "power law" is).** We train the same model at
# widths `[2, 4, 8, 16, 32, 64]` and plot validation loss against width on a
# **log-x** axis. A *power law* `loss ~ width^(-a)` is the empirical shape real
# scaling laws take; plotted against a logarithmic capacity axis it shows up as a
# steady, roughly *straight* downward line rather than a curve that flattens early.
# What to look for: loss falling monotonically with size, with no bounce back up.
# What would falsify the story: an early plateau (more capacity stops helping) or a
# U-turn (bigger models doing *worse* - the classic sign of overfitting). On this
# toy the points should march downward, the miniature echo of the real-world
# finding that simply scaling parameters, data, and compute reliably lowers loss.

# %%
widths = [2, 4, 8, 16, 32, 64]
losses = M.scaling_curve(widths, n_seq=2000, order=2, vocab=10, epochs=300, seed=42)
for w, l in zip(widths, losses):
    print(f"hidden width {w:3d}  ->  validation loss {l:.3f}")

fig = viz.curve({"validation loss": (widths, losses)},
                "model width (capacity)", "cross-entropy loss",
                "Toy scaling law: loss falls as capacity grows", logx=True)
plt.show()

# %% [markdown]
# ## Hypothesis check - H6

# %%
mono = bool(np.all(np.diff(losses) <= 1e-3))
print(f"[H6] validation loss = {[round(l,3) for l in losses]}")
print(f"     monotonically non-increasing in width  -> {'PASS' if mono else 'FAIL'}")

# %% [markdown]
# **Next - S7.** Scale buys fluency, not judgement. The 2022-2026 frontier is
# about steering these models (preference and verifiable-reward training) and
# spending *variable compute to think* - plus new architectures attacking the
# O(n^2) wall. That rung is conceptual.
