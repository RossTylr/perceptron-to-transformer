# %% [markdown]
# # 07 - The frontier (2022-2026): routing, reasoning, and beyond
#
# > Relay position: **the present edge**. *Concept only - no training here.*
#
# **Plain.** The transformer didn't stop the thread; it accelerated it. The last
# few years pushed "let the data decide" further in three directions: which part
# of the network runs (mixture-of-experts), how the model is steered (training on
# human preferences and on automatically *checkable* rewards), and how long it
# thinks before answering (reasoning models that spend extra compute at inference).
# In parallel, new sequence engines attack attention's O(n^2) cost.
#
# **Dev.** This notebook draws three schematics rather than training anything:
# a MoE router, the cost curves of competing sequence operators, and an agentic
# loop. They locate today's systems on the same three axes the repo has tracked.
#
# **Technical.** As of 2026 the production frontier blends these ideas: flagship
# systems route internally and choose how much to deliberate per query; reasoning
# models trained with reinforcement learning from *verifiable* reward (RLVR, e.g.
# the DeepSeek-R1 line from early 2025) made step-by-step reasoning mainstream, with
# process-reward models scoring intermediate steps. State-space models (Mamba) give
# O(n) sequence mixing, sparse/linear-attention variants (RetNet-style) give
# O(n log n), and non-autoregressive *diffusion language models* were a heavy
# theme at ICML 2026. Further out sit neuro-symbolic hybrids and spiking/
# neuromorphic nets. None of this is a separate species - it is the same drift:
# computation conditioned ever more finely on the input.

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

# %% [markdown]
# ## 1 - Mixture-of-Experts: the input chooses *which* compute runs
# Axis A moves from "input-conditioned weights" to "input-conditioned routing".

# %%
fig = viz.moe_schematic()
plt.show()

# %% [markdown]
# ## 2 - The efficiency wall, and what attacks it
# Attention's O(n^2) cost is the pressure; state-space and sparse operators are
# the response.

# %%
fig = viz.cost_complexity(max_n=2048)
plt.show()

# %% [markdown]
# ## 3 - The agentic loop: compute spent at inference
# Reasoning/agent systems plan, act, observe, and reflect - turning *test-time
# compute* into a controllable axis. Axis A reaches "input-conditioned compute".

# %%
fig = viz.agent_loop()
plt.show()

# %% [markdown]
# ## Where the three axes stand in 2026 (open questions, not a hypothesis)
# - **A - dynamicisation:** fixed -> learned -> input-weights (attention) ->
#   routing (MoE) -> **compute** (reasoning). *Open: how far can input-conditioned
#   compute scale, and how is it best supervised?*
# - **B - memory vs parallelism:** attention bought parallel O(1) reach at O(n^2)
#   cost; SSMs trade some expressivity for O(n). *Open: a single operator that is
#   both linear-time and content-addressable.*
# - **C - objective:** logic -> error -> next-token -> preference -> **verifiable
#   reward**. *Open: objectives that certify usefulness/truth, not just plausibility.*
#
# **Next - capstone.** Put the whole 1943->2026 relay on one Minard-style canvas.
