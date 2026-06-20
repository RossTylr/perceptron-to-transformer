"""perceptron_to_transformer.viz - shared, Minard-styled matplotlib helpers for the relay.

Plain:      every chart in the repo is drawn through here, so the whole story
            shares one visual language (parchment, sepia, ink).
Dev:        each function builds and returns a Figure; notebooks call plt.show().
Technical:  palette and styling echo Minard's campaign map - a flowing band,
            quiet grid, serif type - reused for the 1943->2026 capstone.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches

PALETTE = {
    "bg": "#faf3e3", "ink": "#2e2a25", "sepia": "#8c2d04", "teal": "#1f4e5f",
    "gold": "#c79a3a", "muted": "#9b8e72", "grid": "#e4d9bf",
    "advance": "#c98a4b", "retreat": "#3a2f28", "pos": "#1f4e5f", "neg": "#b5651d",
}
EPOCH_COLORS = {  # objective epochs (Axis C)
    "logic": "#7a6b53", "supervised": "#b5651d",
    "self_sup": "#1f4e5f", "preference": "#6a4c93",
}


def apply_minard_style():
    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg"], "axes.facecolor": PALETTE["bg"],
        "savefig.facecolor": PALETTE["bg"], "axes.edgecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"], "text.color": PALETTE["ink"],
        "xtick.color": PALETTE["ink"], "ytick.color": PALETTE["ink"],
        "axes.grid": True, "grid.color": PALETTE["grid"], "grid.linewidth": 0.8,
        "font.family": "serif", "axes.spines.top": False,
        "axes.spines.right": False, "figure.dpi": 110, "axes.titleweight": "bold",
    })


# --------------------------------------------------------------- S1 truth tables
def truth_tables(gates):
    fig, axes = plt.subplots(1, len(gates), figsize=(3.1 * len(gates), 3.1))
    if len(gates) == 1:
        axes = [axes]
    for ax, (name, y) in zip(axes, gates.items()):
        grid = np.array([[y[1], y[3]], [y[0], y[2]]])  # rows: x2=1 top
        ax.imshow(grid, cmap="copper", vmin=0, vmax=1)
        for (r, c), v in np.ndenumerate(grid):
            ax.text(c, r, int(v), ha="center", va="center",
                    fontsize=15, color="white" if v else PALETTE["ink"])
        sep = "linearly separable" if name != "XOR" else "NOT separable"
        ax.set_title(f"{name}\n({sep})", fontsize=11)
        ax.set_xticks([0, 1], ["x1=0", "x1=1"], fontsize=8)
        ax.set_yticks([0, 1], ["x2=1", "x2=0"], fontsize=8)
    fig.suptitle("Boolean targets - one linear unit handles AND/OR but not XOR",
                 fontsize=12)
    fig.tight_layout()
    return fig


# ----------------------------------------------------- S2/S3 decision boundaries
def decision_boundary(models, X, y, titles, suptitle=""):
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.0))
    if n == 1:
        axes = [axes]
    gx, gy = np.meshgrid(np.linspace(-0.3, 1.3, 220), np.linspace(-0.3, 1.3, 220))
    grid = np.c_[gx.ravel(), gy.ravel()]
    for ax, model, title in zip(axes, models, titles):
        Z = model.predict(grid).reshape(gx.shape)
        ax.contourf(gx, gy, Z, levels=[-0.5, 0.5, 1.5],
                    colors=[PALETTE["bg"], PALETTE["advance"]], alpha=0.65)
        ax.contour(gx, gy, Z, levels=[0.5], colors=[PALETTE["sepia"]], linewidths=1.6)
        for cls, mk in [(0, "o"), (1, "s")]:
            m = y == cls
            ax.scatter(X[m, 0], X[m, 1], marker=mk, s=160, zorder=3,
                       edgecolors=PALETTE["ink"], linewidths=1.4,
                       c=[PALETTE["teal"] if cls else PALETTE["retreat"]])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("x1"); ax.set_ylabel("x2")
        ax.set_xlim(-0.3, 1.3); ax.set_ylim(-0.3, 1.3)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------- training curves
def curve(series, xlabel, ylabel, title, logx=False, hline=None):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    colors = [PALETTE["sepia"], PALETTE["teal"], PALETTE["gold"], PALETTE["muted"]]
    for (label, (xs, ys)), col in zip(series.items(), colors):
        ax.plot(xs, ys, marker="o", lw=2, ms=5, color=col, label=label)
    if hline is not None:
        ax.axhline(hline, ls="--", lw=1.2, color=PALETTE["retreat"],
                   label=f"threshold {hline}")
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    if len(series) > 1 or hline is not None:
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def sensitivity_plot(lengths, rnn, lstm):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.semilogy(lengths, np.maximum(rnn, 1e-6), marker="o", lw=2,
                color=PALETTE["neg"], label="vanilla RNN (contractive)")
    ax.semilogy(lengths, np.maximum(lstm, 1e-6), marker="s", lw=2,
                color=PALETTE["pos"], label="LSTM (forget ~ 1)")
    ax.set_xlabel("sequence length L")
    ax.set_ylabel("influence of first token on h_L  (log)")
    ax.set_title("Why recurrence forgets - and gating remembers")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------- S5 attention heatmap
def attention_heatmap(A, gap, length):
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(A, cmap="copper", aspect="equal")
    target = length - 1 - gap
    ax.scatter([target], [length - 1], marker="*", s=320,
               color=PALETTE["teal"], edgecolors="white", linewidths=1.2, zorder=3)
    ax.annotate("last query reads\nthe answer position",
                xy=(target, length - 1), xytext=(target - 0.5, length - 9),
                fontsize=9, color=PALETTE["ink"], ha="center",
                arrowprops=dict(arrowstyle="->", color=PALETTE["ink"]))
    ax.set_xlabel("key position (attended to)")
    ax.set_ylabel("query position")
    ax.set_title(f"Self-attention - one hop to any position (gap={gap})")
    fig.colorbar(im, ax=ax, fraction=0.046, label="attention weight")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------ frontier schematics
def moe_schematic():
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.axis("off")
    ax.add_patch(patches.Rectangle(
        (0.02, 0.42), 0.16, 0.16, fc=PALETTE["teal"], ec=PALETTE["ink"]))
    ax.text(0.10, 0.50, "token", color="white", ha="center", va="center", fontsize=10)
    ax.add_patch(patches.Rectangle((0.30, 0.42), 0.14, 0.16,
                 fc=PALETTE["gold"], ec=PALETTE["ink"]))
    ax.text(0.37, 0.50, "router", ha="center", va="center", fontsize=10)
    ys = np.linspace(0.06, 0.94, 5)
    for k, y in enumerate(ys):
        active = k in (1, 3)
        ax.add_patch(patches.Rectangle((0.62, y - 0.06), 0.16, 0.12,
                     fc=PALETTE["advance"] if active else PALETTE["bg"],
                     ec=PALETTE["ink"], alpha=0.95 if active else 0.5))
        ax.text(0.70, y, f"expert {k+1}", ha="center", va="center", fontsize=8,
                color=PALETTE["ink"])
        ax.annotate("", xy=(0.62, y), xytext=(0.44, 0.50),
                    arrowprops=dict(arrowstyle="->",
                    color=PALETTE["sepia"] if active else PALETTE["muted"],
                    lw=2 if active else 0.8, alpha=1 if active else 0.5))
    ax.annotate("", xy=(0.30, 0.50), xytext=(0.18, 0.50),
                arrowprops=dict(arrowstyle="->", color=PALETTE["ink"], lw=1.6))
    ax.set_title("Mixture-of-Experts - the router picks WHICH compute runs (top-2 of 5)",
                 fontsize=11)
    return fig


def cost_complexity(max_n=2048):
    n = np.arange(8, max_n)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(n, n ** 2, color=PALETTE["neg"], lw=2, label="attention  O(n^2)")
    ax.plot(n, n * np.log2(n), color=PALETTE["gold"], lw=2, label="sparse/RetNet  O(n log n)")
    ax.plot(n, n, color=PALETTE["pos"], lw=2, label="state-space (Mamba)  O(n)")
    ax.set_yscale("log"); ax.set_xscale("log")
    ax.set_xlabel("sequence length n"); ax.set_ylabel("cost (log)")
    ax.set_title("The efficiency wall - and the architectures attacking it")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def agent_loop():
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    nodes = {"plan": (0.5, 0.86), "act / tool": (0.84, 0.5),
             "observe": (0.5, 0.14), "reflect": (0.16, 0.5)}
    for name, (x, y) in nodes.items():
        ax.add_patch(patches.Circle((x, y), 0.11, fc=PALETTE["advance"],
                     ec=PALETTE["ink"], lw=1.4))
        ax.text(x, y, name, ha="center", va="center", fontsize=9)
    order = list(nodes)
    for i in range(len(order)):
        x0, y0 = nodes[order[i]]
        x1, y1 = nodes[order[(i + 1) % len(order)]]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["sepia"],
                    lw=2, connectionstyle="arc3,rad=0.25"))
    ax.text(0.5, 0.5, "test-time\ncompute", ha="center", va="center",
            fontsize=10, color=PALETTE["teal"], style="italic")
    ax.set_title("Agentic loop - compute spent at inference, conditioned on the task",
                 fontsize=11)
    return fig


# --------------------------------------------------------------- capstone Minard
def capstone_minard():
    # milestones: (year, model, axis-A level, objective-epoch)
    ms = [
        (1943, "McCulloch-Pitts", 0.0, "logic"),
        (1958, "Perceptron", 1.0, "supervised"),
        (1986, "Backprop MLP", 1.1, "supervised"),
        (1997, "LSTM", 1.6, "supervised"),
        (2017, "Transformer", 2.0, "self_sup"),
        (2020, "GPT-3 / scaling", 2.1, "self_sup"),
        (2023, "MoE / Mamba", 3.0, "preference"),
        (2025, "Reasoning (RLVR)", 3.8, "preference"),
        (2026, "Agents / frontier", 4.0, "preference"),
    ]
    yrs = np.array([m[0] for m in ms], float)
    lvl = np.array([m[2] for m in ms])
    hw = np.interp(np.arange(len(ms)), [0, len(ms) - 1], [0.05, 0.45])

    x = np.linspace(yrs[0], yrs[-1], 800)
    yc = np.interp(x, yrs, lvl)
    half = np.interp(x, yrs, hw)

    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    # colour the flowing band by objective epoch (Axis C)
    bounds = [(1943, 1958, "logic"), (1958, 2017, "supervised"),
              (2017, 2022, "self_sup"), (2022, 2026, "preference")]
    for lo, hi, ep in bounds:
        m = (x >= lo) & (x <= hi)
        ax.fill_between(x[m], yc[m] - half[m], yc[m] + half[m],
                        color=EPOCH_COLORS[ep], alpha=0.92, lw=0)
    # milestone nodes + labels
    for yr, name, l, ep in ms:
        ax.scatter([yr], [l], s=70, color=PALETTE["bg"],
                   edgecolors=PALETTE["ink"], zorder=5, lw=1.5)
        ax.annotate(f"{int(yr)}\n{name}", (yr, l),
                    xytext=(yr, l + 0.42), ha="center", fontsize=8.5,
                    color=PALETTE["ink"], zorder=6)
    ax.set_xlim(1939, 2030); ax.set_ylim(-0.5, 5.2)
    ax.set_yticks([0, 1, 2, 3, 4],
                  ["fixed\n(hand-set)", "learned\nweights", "input-conditioned\nweights",
                   "input-conditioned\nrouting", "input-conditioned\ncompute"])
    ax.set_xlabel("year")
    ax.set_title("perceptron-to-transformer - one thread: computation becomes data-dependent (1943 -> 2026)\n"
                 "band height = Axis A (dynamicisation)  -  band width = scale  -  colour = Axis C (objective)",
                 fontsize=12)
    # objective legend
    handles = [patches.Patch(color=EPOCH_COLORS[k], label=v) for k, v in
               [("logic", "hand logic"), ("supervised", "supervised error"),
                ("self_sup", "next-token (self-sup)"), ("preference", "preference / verifiable reward")]]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="upper left",
              title="training objective")
    fig.tight_layout()
    return fig
