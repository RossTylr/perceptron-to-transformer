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
#
# **How to read the schematic.** A small *router* network looks at each incoming
# token and sends it to only a few of many "expert" sub-networks; the rest stay
# dark for that token. Follow one token's path: router -> top-k experts -> combine.
# The payoff is that total parameters (capacity) can grow enormously while the
# compute *per token* stays small, because each token only ever touches a handful of
# experts. This is the same drift one notch further: attention let the input pick the
# *weights*; MoE lets the input pick *which whole sub-networks even run*.

# %%
fig = viz.moe_schematic()
plt.show()

# %% [markdown]
# ## 2 - The efficiency wall, and what attacks it
# Attention's O(n^2) cost is the pressure; state-space and sparse operators are
# the response.
#
# **How to read the cost curves.** Each line is "work vs. sequence length `n`" for a
# different sequence operator. Read their *shapes*, not exact values:
# - **O(n^2)** - full attention. Doubling the context quadruples the cost; this is
#   the curve that bends sharply upward and sets the wall.
# - **O(n log n)** - sparse / linear-attention variants (RetNet-style) that score
#   only a structured subset of position pairs.
# - **O(n)** - state-space models (Mamba): a recurrence with a cleverly structured
#   state that mixes the whole sequence in time linear in `n`, the flattest line.
# The gap between the O(n^2) curve and the O(n) curve *is* the prize these new
# operators are chasing - long context without the quadratic tax. The open question
# (noted on the axes) is whether any of them keeps attention's content-addressable
# reach while paying only linear cost.

# %%
fig = viz.cost_complexity(max_n=2048)
plt.show()

# %% [markdown]
# ## 3 - The agentic loop: compute spent at inference
# Reasoning/agent systems plan, act, observe, and reflect - turning *test-time
# compute* into a controllable axis. Axis A reaches "input-conditioned compute".
#
# **How to read the loop.** The diagram is a cycle - plan -> act -> observe ->
# reflect -> plan - rather than a single forward pass. An easy query exits after one
# turn; a hard one goes round many times, *spending more compute the harder the
# problem*. That is the final step of the dynamicisation ladder from notebook 00: the
# input no longer just chooses the weights (attention) or the sub-network (MoE) but
# **how long the machine thinks**.
#
# *Gloss - RLVR and process rewards.* How do you train a model to think *usefully*
# for longer rather than just rambling? **RLVR** - reinforcement learning from
# *verifiable* reward - scores a finished answer by an automatic check that cannot be
# fooled (does the code pass its tests? does the proof check? is the arithmetic
# right?), so the reward signal is grounded in correctness rather than human opinion.
# The DeepSeek-R1 line (early 2025) made this mainstream. *Process-reward models* go
# finer, scoring the *intermediate* reasoning steps, not only the final answer - which
# is Axis C, the objective, taking its latest step: logic -> error -> next-token ->
# human preference -> **verifiable reward**.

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
