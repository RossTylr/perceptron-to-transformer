# %% [markdown]
# # perceptron-to-transformer - 00 - The Thread
#
# **The Fates spin one thread.** This repo follows a single thread of an idea
# from the first artificial neuron (1943) to the reasoning/agentic frontier
# (2026), re-implementing each ancestor of the transformer so the *inheritance*
# is visible rather than asserted.
#
# ---
# ### The one-sentence thesis
# Across 80 years, **computation steadily becomes more data-dependent**: weights
# are first *hand-set* -> then *learned* -> then *computed from the input*
# (attention) -> then *which sub-network runs* is computed from the input (MoE)
# -> then *how long to think* is computed from the input (reasoning).

# %% [markdown]
# ### Triple-register note (how to read every notebook)
# - **Plain:** what the idea is, in words a non-specialist follows.
# - **Dev:** what the code does and why it is structured this way.
# - **Technical:** the maths / the precise claim being tested.
#
# Every rung ends by demonstrating its **own wall** - the failure that motivates
# the next architecture. That relay of failures *is* the connective tissue.

# %% [markdown]
# ### The three axes (each rung is tagged against these; the capstone plots them)
# - **A - dynamicisation:** fixed -> learned -> input-conditioned weights -> routing -> compute
# - **B - memory vs parallelism:** none -> recurrence -> gating -> attention (O(n^2)) -> linear-time SSM
# - **C - objective:** logic-by-hand -> error -> next-token -> human preference -> verifiable reward

# %% [markdown]
# ## The spine: one task ladder, threaded through every model
# `perceptron_to_transformer.tasks` exposes four toy problems of rising difficulty. Every
# architecture in the repo is tested on the *same* ladder.

# %%
import os, sys
_cwd = os.getcwd()                                    # nbconvert runs in notebooks/
ROOT = os.path.dirname(_cwd) if os.path.basename(_cwd) == "notebooks" else _cwd
sys.path.insert(0, ROOT)                              # ROOT-relative import

import numpy as np
from perceptron_to_transformer import tasks
from perceptron_to_transformer.determinism import sentinel, seed_everything

seed_everything(42)
print("Ladder rungs:", list(tasks.LADDER))

# %% [markdown]
# **Rung 1 - logic gates** (a 1943 threshold unit can do these *by hand*):

# %%
X, y = tasks.logic_gate("and")
print("AND inputs:\n", X.astype(int))
print("AND target:", y.astype(int))

# %% [markdown]
# **Rung 2 - XOR** (the 1969 wall: not linearly separable):

# %%
X, y = tasks.xor()
print("XOR target:", y.astype(int), " <- no single straight line separates these")

# %% [markdown]
# **Rung 3 - delayed recall** (exposes memory/order: output = token `gap` steps back):

# %%
X, y = tasks.recall(n_seq=4, length=8, gap=3)
print("sequences:\n", X)
print("targets (token 3 steps before end):", y)

# %% [markdown]
# **Rung 4 - toy next-token** (the objective that scales into the LLM era):

# %%
X, y = tasks.next_token(n_seq=2, length=8)
print("inputs :\n", X)
print("targets:\n", y, " <- the rule to learn is '+1 mod V'")

# %% [markdown]
# ## Determinism sentinel - *sensors, not actuators*
# RAIE discipline: every result must reproduce under `seed=42`. The sentinel
# runs each generator **twice** and SHA-256-compares the outputs. It *reports*;
# it never mutates or silently 'fixes' state.

# %%
for name, fn in tasks.LADDER.items():
    r = sentinel(fn)
    flag = "OK" if r["deterministic"] else "XX"
    print(f"[{flag}] {name:14s} sha256[:12]={r['sha256'][:12]}  deterministic={r['deterministic']}")

# %% [markdown]
# ## Status
# **S0 complete** - thesis, three axes, task-ladder spine, determinism sentinel.
# All four rungs reproduce under `seed=42`; this notebook is the execution gate.
#
# **Next slices** (each ~50-100 LOC; MAAFI before each gate; human confirm at boundary):
# - **S1** McCulloch-Pitts (1943) - hand-wired logic; *no learning* -> tests **H1**
# - **S2** Hebb -> Perceptron (1949/58) - learns; *fails XOR* -> tests **H2**
# - **S3** Backprop MLP (1986) - *solves XOR* -> tests **H3**
# - **S4** RNN/LSTM (1997) - sequences; *decays with gap* -> tests **H4**
# - **S5** Attention/Transformer (2014/17) - *flat recall* -> tests **H5**
# - **S6** Pretrain + scaling (2018-20) - toy scaling law -> tests **H6**
# - **S7** Frontier (2026) - MoE/SSM/diffusion-LLM/agents (concept) + capstone Minard
