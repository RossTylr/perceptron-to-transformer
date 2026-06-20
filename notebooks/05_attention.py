# %% [markdown]
# # 05 - Attention & the Transformer (2014/2017): weights from the data
#
# > Relay position: **the pivot of the whole thread**. Tests **H5**.
#
# **Plain.** Instead of squeezing a sequence through a single running memory,
# attention lets each position *look at all the others at once* and pull in
# whatever it needs. The "how much to pull from where" is computed live from the
# content - so the connection weights are no longer fixed after training; they are
# recomputed for every input. Reaching a clue 40 steps back costs the same as
# reaching one 2 steps back: a single hop.
#
# **Dev.** To make the mechanism legible we *construct* a single attention head
# (`constructed_attention`) whose last-position query matches the key at the
# answer position. The heatmap shows exactly where it looks; recall accuracy is
# flat across every gap. A trained head discovers patterns like this on its own.
#
# **Technical.** Scaled dot-product attention is `softmax(Q K^T / sqrt(d)) V`. The
# combination weights `A` are a function of the input, giving **input-conditioned
# weights** - the next rung on Axis A. Path length between any two positions is
# O(1), which removes the long-range decay of recurrence. The cost: the `n x n`
# attention matrix is **O(n^2)** in sequence length, and compute per token is
# fixed - the walls S6/S7 push against.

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
# ## One head reads any position in a single hop

# %%
length, gap = 50, 40
Xc, yc = tasks.recall(n_seq=600, length=length, gap=gap, vocab=10, seed=42)
pred, A = M.constructed_attention(Xc, gap)
print(f"recall accuracy at gap={gap}: {M.accuracy(pred, yc):.2f}")
fig = viz.attention_heatmap(A, gap, length)
plt.show()

# %% [markdown]
# ## Recall stays flat where recurrence decayed
# Same task as S4 - compare the curves.

# %%
gaps = [2, 10, 20, 30, 40]
att_acc = []
for gp in gaps:
    Xc, yc = tasks.recall(n_seq=600, length=50, gap=gp, vocab=10, seed=42)
    p, _ = M.constructed_attention(Xc, gp)
    att_acc.append(M.accuracy(p, yc))
    print(f"gap={gp:2d}  attention recall accuracy = {att_acc[-1]:.2f}")

fig = viz.curve({"self-attention": (gaps, att_acc)},
                "recall gap (steps back)", "accuracy",
                "Attention: gap-invariant recall (contrast S4's decay)", hline=1 / 10)
plt.show()

# %% [markdown]
# ## Hypothesis check - H5

# %%
flat = min(att_acc)
print(f"[H5] attention recall accuracy across gaps = {[round(a,2) for a in att_acc]}")
print(f"     minimum = {flat:.2f} >= 0.99 (flat, gap-invariant)  -> {'PASS' if flat >= 0.99 else 'FAIL'}")

# %% [markdown]
# **Next - S6.** Attention made *what to compute* depend on the data. The next
# leap was scale: train one such model on oceans of text with a single
# self-supervised objective and watch capability climb (2018-2020).
