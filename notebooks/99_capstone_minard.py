# %% [markdown]
# # 99 - Capstone: the thread on one canvas
#
# > Relay position: **the synthesis**.
#
# **Plain.** Everything in this repo is one story. From a hand-wired neuron in
# 1943 to reasoning agents in 2026, each step let the *data* decide a little more
# of what the machine computes. This final figure draws that single thread.
#
# **Dev.** `viz.capstone_minard()` renders a Minard-style flowing band along the
# years: its **height** is Axis A (how data-dependent the computation is), its
# **width** is scale, and its **colour** is Axis C (the training objective of the
# era). Milestones are the rungs you just built.
#
# **Technical.** The relay was never a list of unrelated tricks; it is a single
# trajectory of *dynamicisation*. Read the band bottom-to-top across time:
# fixed weights -> learned weights -> input-conditioned weights -> input-conditioned
# routing -> input-conditioned compute.

# %%
import os, sys
_cwd = os.getcwd()
ROOT = os.path.dirname(_cwd) if os.path.basename(_cwd) == "notebooks" else _cwd
sys.path.insert(0, ROOT)
%matplotlib inline
import matplotlib.pyplot as plt
from perceptron_to_transformer import viz
from perceptron_to_transformer.determinism import seed_everything
seed_everything(42); viz.apply_minard_style()

# %%
fig = viz.capstone_minard()
plt.show()

# %% [markdown]
# ## The three axes across the relay
#
# | Rung | Year | Model | A - dynamicisation | B - memory/parallelism | C - objective |
# |---|---|---|---|---|---|
# | S1 | 1943 | McCulloch-Pitts | fixed (hand-set) | none | logic by hand |
# | S2 | 1958 | Perceptron | learned weights | none | supervised error |
# | S3 | 1986 | Backprop MLP | learned weights | none | supervised error |
# | S4 | 1997 | RNN / LSTM | learned + gating | recurrence | supervised error |
# | S5 | 2017 | Transformer | input-conditioned weights | attention O(n^2) | next-token |
# | S6 | 2018-20 | Pretrain + scaling | input-conditioned weights | attention O(n^2) | next-token (self-sup) |
# | S7 | 2022-26 | MoE / SSM / reasoning / agents | routing + compute | linear-time SSM | preference / verifiable reward |
#
# **One sentence:** *across 80 years, computation became progressively more
# data-dependent - and that single axis (A) is the spine of the whole field.*

# %% [markdown]
# ## Bridge (optional): where this lineage points for FAER-MIL / MNEMOSYNE
# The modern end of this thread - a sequence model that maps a stream of state to
# a prediction - is exactly the shape of **MNEMOSYNE**: a surrogate that reads a
# patient's trajectory and the system's state and estimates
# `P(survival | patient_state, system_state, t+12h)`. The relay's lesson applies
# directly: prefer architectures whose attention/recurrence can reach the
# decisive moment in a casualty's timeline in as few hops as possible, and choose
# an objective (Axis C) that is *verifiable* against simulated outcomes rather than
# merely plausible. The genealogy is not a museum - it is a design checklist.
