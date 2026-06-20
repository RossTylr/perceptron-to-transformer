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
#
# **Q, K, V in plain words.** Attention reframes memory as *lookup*. Every position
# emits three vectors: a **query** ("what am I looking for?"), a **key** ("what do I
# offer?"), and a **value** ("what I will hand over if matched"). A position scores
# every other position by how well its query aligns with their keys (a dot product),
# turns those scores into weights that sum to 1 (softmax), and reads back the
# weighted blend of their values. No information is squeezed through a running state
# - each position pulls directly from any other in **one hop**.
#
# **Worked example - softmax(Q K^T / sqrt(d)) V on a 2-token toy.** Say the last
# position's query lands scores `[2.0, 0.0]` against the keys at two earlier
# positions (after dividing by `sqrt(d)`, which just keeps the numbers from blowing
# up as the vector dimension `d` grows). Softmax exponentiates and normalises:
# `e^2 / (e^2 + e^0) ~ 0.88` and `e^0 / (e^2 + e^0) ~ 0.12`. So the output is
# `0.88 * value_1 + 0.12 * value_2` - almost entirely the first position's value.
# Those two weights `[0.88, 0.12]` are one row of the attention matrix `A`. Crucially
# they were *computed from this input*; a different input yields different scores and
# thus a different wiring. That is the rung's whole thesis - **input-conditioned
# weights**.
#
# **How to read the heatmap below.** We hand-build a head whose last-position query
# is aligned to the key sitting `gap` steps back. The heatmap is the matrix `A`:
# rows are "from" positions, columns are "to" positions, brightness is weight. You
# will see a single bright cell (or short bright diagonal) offset from the diagonal
# by exactly `gap` - the read head reaching straight to the answer position. One
# bright off-diagonal stripe = one hop = `O(1)` reach, no matter how large `gap` is.

# %%
length, gap = 50, 40
Xc, yc = tasks.recall(n_seq=600, length=length, gap=gap, vocab=10, seed=42)
pred, A = M.constructed_attention(Xc, gap)
print(f"recall accuracy at gap={gap}: {M.accuracy(pred, yc):.2f}")
fig = viz.attention_heatmap(A, gap, length)
plt.show()

# %% [markdown]
# ## Recall stays flat where recurrence decayed
# Same task as S4 - compare the curves. In notebook 04 the RNN's accuracy slid
# toward chance as `gap` grew (geometric decay); here the line should sit pinned at
# the top across *every* gap. Same task, same gaps, different architecture - so the
# flatness is caused purely by the `O(1)` path length attention provides. This is
# the single most important before/after comparison in the whole relay.
#
# *Gloss - the cost of the gift.* Reaching everywhere in one hop is not free: scoring
# every position against every other builds an `n x n` attention matrix, so compute
# and memory grow as **O(n^2)** in sequence length `n`. And the work spent per token
# is *fixed* regardless of how hard the token is. Those two facts - the quadratic
# cost and the constant per-token compute - are precisely the walls notebooks 06 and
# 07 push against.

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
