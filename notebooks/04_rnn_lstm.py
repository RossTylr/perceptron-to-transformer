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
