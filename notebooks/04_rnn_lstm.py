# %% [markdown]
# # 04 - Recurrence & the LSTM (1986/1997): memory, and why it leaks
#
# > Relay position: **sequences**. Tests **H4**.
#
# **Plain.** A recurrent network reads a sequence one step at a time, carrying a
# running summary (a "hidden state") forward. In principle it can remember
# anything. In practice a plain RNN *forgets*: the further back the clue, the
# fainter its trace. The LSTM adds gates and an additive memory lane so important
# things survive much longer.
#
# **Dev.** We use the `recall` task: output the token that appeared `gap` steps
# before the end. We train a vanilla `RNN` (hand-written BPTT) at several gaps and
# watch accuracy fall. Then a forward-only *sensitivity* probe shows the mechanism:
# a contractive RNN's influence from step 0 vanishes geometrically with length,
# while an `LSTM` whose forget gate sits near 1 preserves it.
#
# **Technical.** Backprop-through-time multiplies many Jacobians; if their
# spectral radius is < 1 the gradient (and the forward signal) vanishes
# exponentially in the gap. The LSTM's cell update `c_t = f * c_{t-1} + i * g`
# gives a near-identity path (the "constant error carousel") when `f -> 1`. The
# wall that remains: recurrence is inherently *sequential* and still struggles at
# long range.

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
# ## A vanilla RNN forgets as the gap grows
# Train one small RNN per gap on length-50 sequences (this is the heaviest cell).
#
# **The task, and what to watch.** `recall(gap=k)` asks the network to output the
# token it saw `k` steps before the end - pure memory, nothing to compute. An RNN
# reads left to right, overwriting one fixed-size hidden state `h` at every step:
# `h_t = tanh(W h_{t-1} + U x_t)`. The clue at step `t-k` has to survive `k` rounds
# of being mashed together with everything since. Watch the printed accuracies fall
# as `gap` grows, and note the `correlation(gap, accuracy)` line: it should come out
# **negative** - farther back means worse recall. Chance is 1/10 (ten-symbol vocab),
# the floor the curve sinks toward.
#
# *Gloss - BPTT.* "Backprop through time" is ordinary backprop applied to the RNN
# *unrolled* into one deep feed-forward net, one layer per timestep. A length-50
# sequence is effectively a 50-layer network sharing the same weights - which is
# exactly why the gradient has so far to travel, and so much to decay along the way.

# %%
gaps = [2, 10, 20, 30, 40]
rnn_acc = []
for gp in gaps:
    Xc, yc = tasks.recall(n_seq=800, length=50, gap=gp, vocab=10, seed=42)
    net = M.RNN(vocab=10, n_hid=32, seed=42).fit(Xc, yc, epochs=50, lr=1e-2)
    a = M.accuracy(net.predict(Xc), yc)
    rnn_acc.append(a)
    print(f"gap={gp:2d}  RNN recall accuracy = {a:.2f}")
corr = float(np.corrcoef(gaps, rnn_acc)[0, 1])
print(f"correlation(gap, accuracy) = {corr:.2f}   (chance = {1/10:.2f})")

# %%
fig = viz.curve({"vanilla RNN": (gaps, rnn_acc)},
                "recall gap (steps back)", "accuracy",
                "Recall accuracy decays with distance", hline=1 / 10)
plt.show()

# %% [markdown]
# ## The mechanism: vanishing vs preserved signal
# Accuracy falling is the *symptom*; this probe shows the *cause*. We measure how
# much the hidden state at the final step still depends on the input at step 0 - the
# "sensitivity" - as the sequence length `L` grows.
#
# **Reading the two sensitivity arrays as geometric decay.** Look at the printed
# `RNN sensitivity` list across lengths `[2, 5, 10, 20, 40]`: each entry is a small
# fraction of the previous one, shrinking by a roughly *constant ratio* per step.
# That constant-ratio shrinkage is the signature of **geometric (exponential) decay**
# - the signal from step 0 does not fade linearly, it is repeatedly multiplied by a
# factor below 1 and so collapses toward zero. The `LSTM sensitivity` list, by
# contrast, stays near its starting value: the early input is still legible at
# `L=40`.
#
# *Gloss - why it decays (Jacobians and spectral radius).* Propagating influence
# across one RNN step multiplies by that step's Jacobian (the matrix of partial
# derivatives `d h_t / d h_{t-1}`). Across `L` steps you multiply `L` of them. The
# **spectral radius** is the largest factor by which such a matrix can stretch a
# vector; for a stable `tanh` RNN it is below 1, so a product of `L` of them shrinks
# like `(radius)^L` - vanishing exponentially. That same product is what carries the
# *gradient* backward, so the network also cannot *learn* long-range links: the
# vanishing-gradient problem and the forgetting are one phenomenon seen from two
# ends.
#
# *Gloss - the LSTM's fix (constant error carousel).* The LSTM adds a separate
# memory lane `c` updated *additively*: `c_t = f * c_{t-1} + i * g`, where the
# forget gate `f` is between 0 and 1. When the network learns to set `f` near 1, the
# update is almost `c_t = c_{t-1} + (something)` - a near-identity path that *adds*
# rather than *multiplies*, so old information rides along undamped. That protected
# additive highway is the "constant error carousel," and it is why the LSTM's
# sensitivity curve stays flat where the RNN's nosedives.

# %%
Ls = [2, 5, 10, 20, 40]
sens_rnn = M.sensitivity_vs_length("rnn", Ls)
sens_lstm = M.sensitivity_vs_length("lstm", Ls)
fig = viz.sensitivity_plot(Ls, sens_rnn, sens_lstm)
plt.show()
print("RNN  sensitivity:", [round(v, 3) for v in sens_rnn])
print("LSTM sensitivity:", [round(v, 3) for v in sens_lstm])

# %% [markdown]
# ## Hypothesis check - H4

# %%
print(f"[H4] corr(gap, RNN accuracy) = {corr:.2f} < 0  -> {'PASS' if corr < 0 else 'FAIL'}")
print(f"     LSTM preserves early-token influence where the RNN loses it "
      f"({sens_lstm[-1]:.2f} vs {sens_rnn[-1]:.3f} at L={Ls[-1]}).")

# %% [markdown]
# **Next - S5.** Gating helps, but reading a sequence step-by-step is slow and
# still leaks at long range. What if every position could look directly at every
# other position, in one hop? That is attention (2014/17).
