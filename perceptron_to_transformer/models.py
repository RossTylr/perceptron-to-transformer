"""perceptron_to_transformer.models - every architecture in the relay, from scratch, in numpy.

Plain:      one class per ancestor of the transformer; each is small enough to
            read top-to-bottom and fast enough to train in seconds.
Dev:        pure numpy, seeded, with a tiny Adam optimiser and hand-written
            backward passes (grad-checked in `selfcheck()`).
Technical:  the architectures are chosen to expose, in order, the walls that
            motivate the next model. Constructed (not trained) attention is used
            in S5 to make the gap-invariant copy mechanism explicit.
"""
from __future__ import annotations
import numpy as np

SEED = 42


# ---------------------------------------------------------------- utilities
def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def onehot(idx, k):
    idx = np.asarray(idx)
    out = np.zeros(idx.shape + (k,))
    np.put_along_axis(out, idx[..., None], 1.0, axis=-1)
    return out


def cross_entropy(probs, y):
    n = len(y)
    return float(-np.mean(np.log(probs[np.arange(n), y] + 1e-12)))


def accuracy(pred, y):
    return float(np.mean(np.asarray(pred) == np.asarray(y)))


class Adam:
    """Minimal Adam over a dict of parameter arrays (in-place)."""

    def __init__(self, params, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps = params, lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads):
        self.t += 1
        for k in self.p:
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            self.p[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


# ----------------------------------------------------- S1 - McCulloch-Pitts
class McCullochPitts:
    """1943: fixed weights + a hard threshold. There is no learning rule."""

    def __init__(self, w, theta):
        self.w = np.asarray(w, float)
        self.theta = float(theta)

    def __call__(self, X):
        return (np.asarray(X, float) @ self.w >= self.theta).astype(int)


def mp_gate(kind):
    """Hand-wired threshold units. AND/OR are realisable; XOR is not (1 unit)."""
    if kind == "and":
        return McCullochPitts([1, 1], 2)
    if kind == "or":
        return McCullochPitts([1, 1], 1)
    raise ValueError(kind)


# ---------------------------------------------------------- S2 - Perceptron
class Perceptron:
    """1958: a single linear threshold unit trained by the perceptron rule."""

    def __init__(self, n_in, seed=SEED):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.1, n_in)
        self.b = 0.0
        self.history = []

    def predict(self, X):
        return (np.asarray(X, float) @ self.w + self.b > 0).astype(int)

    def fit(self, X, y, epochs=60, lr=0.1):
        X, y = np.asarray(X, float), np.asarray(y, int)
        for _ in range(epochs):
            for xi, yi in zip(X, y):
                pred = 1 if (xi @ self.w + self.b) > 0 else 0
                err = yi - pred
                self.w += lr * err * xi
                self.b += lr * err
            self.history.append(accuracy(self.predict(X), y))
        return self


# ---------------------------------------------------------------- S3 - MLP
class MLP:
    """1986: one hidden layer + backprop. Bends space, so it solves XOR."""

    def __init__(self, n_in, n_hid, n_out, seed=SEED):
        rng = np.random.default_rng(seed)
        self.P = {
            "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hid)),
            "b1": np.zeros(n_hid),
            "W2": rng.normal(0, np.sqrt(2 / n_hid), (n_hid, n_out)),
            "b2": np.zeros(n_out),
        }
        self.history = []

    def forward(self, X):
        P = self.P
        z1 = X @ P["W1"] + P["b1"]
        a1 = np.tanh(z1)
        p = softmax(a1 @ P["W2"] + P["b2"])
        return p, (X, a1)

    def predict(self, X):
        p, _ = self.forward(np.asarray(X, float))
        return p.argmax(1)

    def loss(self, X, y):
        p, _ = self.forward(np.asarray(X, float))
        return cross_entropy(p, y)

    def grads(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        n = len(y)
        p, (X, a1) = self.forward(X)
        dz2 = p.copy()
        dz2[np.arange(n), y] -= 1
        dz2 /= n
        dW2 = a1.T @ dz2
        db2 = dz2.sum(0)
        dz1 = (dz2 @ self.P["W2"].T) * (1 - a1 ** 2)
        dW1 = X.T @ dz1
        db1 = dz1.sum(0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def fit(self, X, y, epochs=400, lr=0.05, batch=None, seed=SEED):
        X, y = np.asarray(X, float), np.asarray(y, int)
        opt = Adam(self.P, lr=lr)
        rng = np.random.default_rng(seed)
        n = len(y)
        for _ in range(epochs):
            if batch is None:
                opt.step(self.grads(X, y))
            else:
                for s in range(0, n, batch):
                    idx = rng.permutation(n)[s:s + batch]
                    opt.step(self.grads(X[idx], y[idx]))
            self.history.append(self.loss(X, y))
        return self


# ----------------------------------------------------------- S4 - RNN, LSTM
class RNN:
    """1986/90: a vanilla recurrent net. Memory decays with sequence length."""

    def __init__(self, vocab, n_hid, seed=SEED):
        rng = np.random.default_rng(seed)
        self.V, self.H = vocab, n_hid
        s = 1 / np.sqrt(n_hid)
        self.P = {
            "Wxh": rng.normal(0, s, (vocab, n_hid)),
            "Whh": rng.normal(0, s, (n_hid, n_hid)),
            "bh": np.zeros(n_hid),
            "Why": rng.normal(0, s, (n_hid, vocab)),
            "by": np.zeros(vocab),
        }
        self.history = []

    def forward(self, X):
        P = self.P
        n, L = X.shape
        Xo = onehot(X, self.V)
        hs = np.zeros((L + 1, n, self.H))
        for t in range(L):
            hs[t + 1] = np.tanh(Xo[:, t, :] @ P["Wxh"] + hs[t] @ P["Whh"] + P["bh"])
        p = softmax(hs[L] @ P["Why"] + P["by"])
        return p, (Xo, hs)

    def predict(self, X):
        p, _ = self.forward(np.asarray(X, int))
        return p.argmax(1)

    def loss(self, X, y):
        p, _ = self.forward(np.asarray(X, int))
        return cross_entropy(p, y)

    def grads(self, X, y):
        P = self.P
        X, y = np.asarray(X, int), np.asarray(y, int)
        n, L = X.shape
        p, (Xo, hs) = self.forward(X)
        dl = p.copy()
        dl[np.arange(n), y] -= 1
        dl /= n
        dWhy, dby = hs[L].T @ dl, dl.sum(0)
        dh = dl @ P["Why"].T
        dWxh = np.zeros_like(P["Wxh"])
        dWhh = np.zeros_like(P["Whh"])
        dbh = np.zeros_like(P["bh"])
        for t in reversed(range(L)):
            dz = dh * (1 - hs[t + 1] ** 2)
            dWxh += Xo[:, t, :].T @ dz
            dWhh += hs[t].T @ dz
            dbh += dz.sum(0)
            dh = dz @ P["Whh"].T
        return {"Wxh": dWxh, "Whh": dWhh, "bh": dbh, "Why": dWhy, "by": dby}

    def fit(self, X, y, epochs=120, lr=1e-2, batch=128, seed=SEED):
        X, y = np.asarray(X, int), np.asarray(y, int)
        opt, rng, n = Adam(self.P, lr=lr), np.random.default_rng(seed), len(y)
        for _ in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, batch):
                b = idx[s:s + batch]
                opt.step(self.grads(X[b], y[b]))
            self.history.append(accuracy(self.predict(X), y))
        return self


class LSTM:
    """1997: gated recurrence. An additive cell state preserves memory."""

    def __init__(self, vocab, n_hid, seed=SEED):
        rng = np.random.default_rng(seed)
        self.V, self.H = vocab, n_hid
        H, s = n_hid, 1 / np.sqrt(n_hid)
        self.P = {
            "W": rng.normal(0, s, (vocab + H, 4 * H)),
            "b": np.zeros(4 * H),
            "Why": rng.normal(0, s, (H, vocab)),
            "by": np.zeros(vocab),
        }
        self.P["b"][H:2 * H] = 1.0  # forget-gate bias -> remember by default
        self.history = []

    def forward(self, X):
        P, H = self.P, self.H
        n, L = X.shape
        Xo = onehot(X, self.V)
        h, c = np.zeros((n, H)), np.zeros((n, H))
        cache = []
        for t in range(L):
            cprev_h, cprev = h, c
            z = np.concatenate([Xo[:, t, :], cprev_h := h], axis=1) @ P["W"] + P["b"]
            i, f = sigmoid(z[:, :H]), sigmoid(z[:, H:2 * H])
            o, g = sigmoid(z[:, 2 * H:3 * H]), np.tanh(z[:, 3 * H:])
            c = f * cprev + i * g
            tc = np.tanh(c)
            h = o * tc
            cache.append((Xo[:, t, :], cprev_h, cprev, i, f, o, g, c, tc))
        p = softmax(h @ P["Why"] + P["by"])
        return p, (cache, h)

    def predict(self, X):
        p, _ = self.forward(np.asarray(X, int))
        return p.argmax(1)

    def loss(self, X, y):
        p, _ = self.forward(np.asarray(X, int))
        return cross_entropy(p, y)

    def grads(self, X, y):
        P, H = self.P, self.H
        X, y = np.asarray(X, int), np.asarray(y, int)
        n, L = X.shape
        p, (cache, hL) = self.forward(X)
        dl = p.copy()
        dl[np.arange(n), y] -= 1
        dl /= n
        dWhy, dby = hL.T @ dl, dl.sum(0)
        dh = dl @ P["Why"].T
        dc = np.zeros((n, H))
        dW = np.zeros_like(P["W"])
        db = np.zeros_like(P["b"])
        for t in reversed(range(L)):
            x_t, hprev, cprev, i, f, o, g, c, tc = cache[t]
            do = dh * tc
            dtc = dh * o
            dct = dc + dtc * (1 - tc ** 2)
            df, di, dg = dct * cprev, dct * g, dct * i
            dc = dct * f
            dz = np.concatenate([di * i * (1 - i), df * f * (1 - f),
                                 do * o * (1 - o), dg * (1 - g ** 2)], axis=1)
            z_in = np.concatenate([x_t, hprev], axis=1)
            dW += z_in.T @ dz
            db += dz.sum(0)
            dxh = dz @ P["W"].T
            dh = dxh[:, self.V:]
        return {"W": dW, "b": db, "Why": dWhy, "by": dby}

    def fit(self, X, y, epochs=120, lr=1e-2, batch=128, seed=SEED):
        X, y = np.asarray(X, int), np.asarray(y, int)
        opt, rng, n = Adam(self.P, lr=lr), np.random.default_rng(seed), len(y)
        for _ in range(epochs):
            idx = rng.permutation(n)
            for s in range(0, n, batch):
                b = idx[s:s + batch]
                opt.step(self.grads(X[b], y[b]))
            self.history.append(accuracy(self.predict(X), y))
        return self


def sensitivity_vs_length(kind, lengths, vocab=6, n_hid=32, seed=SEED, eps=1e-3):
    """Finite-difference sensitivity d(h_L)/d(first token) vs sequence length.

    Mechanism probe (forward-only), set in the canonical regimes:
      * RNN  - recurrent matrix made contractive (spectral radius ~0.8): the
               influence of the first input vanishes geometrically with length.
      * LSTM - forget gate held near 1: the additive cell state preserves it.
    """
    rng = np.random.default_rng(seed)
    if kind == "rnn":
        net = RNN(vocab, n_hid, seed=seed)
        W = net.P["Whh"]
        radius = max(abs(np.linalg.eigvals(W)))
        net.P["Whh"] = W * (0.8 / radius)      # contractive -> vanishing
        net.P["bh"][:] = 0.0
    else:
        net = LSTM(vocab, n_hid, seed=seed)
        net.P["b"][n_hid:2 * n_hid] = 5.0       # forget ~0.99 -> preserve
    out = []
    for L in lengths:
        X = rng.integers(1, vocab, size=(64, L))
        Xo = onehot(X, vocab)
        h0 = _forward_from_embed(net, Xo, kind)
        Xp = Xo.copy()
        Xp[:, 0, :] += eps
        h1 = _forward_from_embed(net, Xp, kind)
        out.append(float(np.mean(np.linalg.norm(h1 - h0, axis=1)) / eps))
    return np.array(out)


def _forward_from_embed(net, Xo, kind):
    """Run a forward pass from a (possibly perturbed) embedding tensor."""
    P = net.P
    n, L, _ = Xo.shape
    H = net.H
    if kind == "rnn":
        h = np.zeros((n, H))
        for t in range(L):
            h = np.tanh(Xo[:, t, :] @ P["Wxh"] + h @ P["Whh"] + P["bh"])
        return h
    h, c = np.zeros((n, H)), np.zeros((n, H))
    for t in range(L):
        z = np.concatenate([Xo[:, t, :], h], axis=1) @ P["W"] + P["b"]
        i, f = sigmoid(z[:, :H]), sigmoid(z[:, H:2 * H])
        o, g = sigmoid(z[:, 2 * H:3 * H]), np.tanh(z[:, 3 * H:])
        c = f * c + i * g
        h = o * np.tanh(c)
    return h


# --------------------------------------------------------- S5 - Attention
def constructed_attention(X, gap, scale=12.0):
    """A hand-built single head that copies the token `gap` steps before the end.

    Shows the property a trained head discovers: the query at the last position
    matches the key at the answer position in ONE hop, regardless of `gap`.
    Returns (predicted_tokens, full_attention_matrix LxL for the first sequence).
    """
    n, L = X.shape
    pos = np.arange(L)
    # queries/keys live in position space; query_i points at (i - gap)
    K = onehot(pos, L)                      # (L, L) key per position
    target_pos = np.clip(pos - gap, 0, L - 1)
    Q = onehot(target_pos, L)               # (L, L) query per position
    scores = scale * (Q @ K.T)              # (L, L)
    A = softmax(scores, axis=-1)            # each query attends to its target
    # values are token identities; output = attended token
    Vtok = onehot(X, int(X.max()) + 1)      # (n, L, V)
    attended = np.einsum("ij,njv->niv", A, Vtok)  # (n, L, V)
    pred_last = attended[:, -1, :].argmax(1)      # readout at last position
    return pred_last, A


# ---------------------------------------------------- S6 - toy scaling law
def scaling_curve(widths, n_seq=2000, order=2, vocab=10, epochs=300, seed=SEED):
    """Fit the markov map with MLPs of increasing width; return val CE losses."""
    from . import tasks
    X, y = tasks.markov(n_seq=n_seq, order=order, vocab=vocab, seed=seed)
    Xo = onehot(X, vocab).reshape(len(X), -1)         # (n, order*vocab)
    ntr = int(0.7 * len(X))
    Xtr, ytr, Xva, yva = Xo[:ntr], y[:ntr], Xo[ntr:], y[ntr:]
    losses = []
    for w in widths:
        m = MLP(Xtr.shape[1], int(w), vocab, seed=seed)
        m.fit(Xtr, ytr, epochs=epochs, lr=0.02, batch=256)
        losses.append(m.loss(Xva, yva))
    return np.array(losses)


# --------------------------------------------------------------- self-check
def _grad_check(model, X, y, keys, eps=1e-5, tol=2e-3):
    g = model.grads(X, y)
    worst, ok = 0.0, True
    rng = np.random.default_rng(0)
    for k in keys:
        P, G = model.P[k], g[k]
        flat = list(np.ndindex(P.shape))
        for ix in [flat[i] for i in rng.choice(len(flat), min(6, len(flat)), replace=False)]:
            old = P[ix]
            P[ix] = old + eps; lp = model.loss(X, y)
            P[ix] = old - eps; lm = model.loss(X, y)
            P[ix] = old
            num, ana = (lp - lm) / (2 * eps), G[ix]
            rel = abs(num - ana) / max(1e-9, abs(num) + abs(ana))
            worst = max(worst, rel)
            ok = ok and rel <= tol
    return ok, worst


def selfcheck():
    from . import tasks
    np.random.seed(SEED)
    print("=" * 64)
    print("GRADIENT CHECKS (analytic vs numerical)")
    Xx, yx = tasks.xor()
    yx = yx.astype(int)
    mlp = MLP(2, 8, 2)
    print("  MLP  :", _grad_check(mlp, Xx, yx, ["W1", "b1", "W2", "b2"]))
    rng = np.random.default_rng(1)
    Xr = rng.integers(1, 6, size=(16, 6))
    yr = Xr[:, -3]
    print("  RNN  :", _grad_check(RNN(6, 12), Xr, yr, ["Wxh", "Whh", "bh", "Why", "by"]))
    print("  LSTM :", _grad_check(LSTM(6, 12), Xr, yr, ["W", "b", "Why", "by"]))

    print("=" * 64)
    print("PRE-REGISTERED METRICS")

    # H2 - perceptron fails XOR (<=0.75); sanity: solves AND
    p_xor = Perceptron(2).fit(*[np.asarray(a) for a in tasks.xor()])
    Xa, ya = tasks.logic_gate("and")
    p_and = Perceptron(2).fit(Xa, ya)
    print(f"  H2 perceptron XOR acc = {p_xor.history[-1]:.2f}  (<=0.75)   AND acc = {p_and.history[-1]:.2f}")

    # H3 - MLP solves XOR (>=0.99)
    mlp = MLP(2, 8, 2).fit(Xx, yx, epochs=500)
    print(f"  H3 MLP XOR acc       = {accuracy(mlp.predict(Xx), yx):.2f}  (>=0.99)")

    # H4 - RNN recall decays with gap; corr<0  (long sequences expose the wall)
    gaps = [2, 10, 20, 30, 40]
    rnn_acc = []
    for gp in gaps:
        Xc, yc = tasks.recall(n_seq=800, length=50, gap=gp, vocab=10, seed=SEED)
        net = RNN(10, 32, seed=SEED).fit(Xc, yc, epochs=50, lr=1e-2)
        rnn_acc.append(accuracy(net.predict(Xc), yc))
    corr = float(np.corrcoef(gaps, rnn_acc)[0, 1])
    print(f"  H4 RNN recall acc by gap {gaps} = {[round(a,2) for a in rnn_acc]}  corr={corr:.2f} (<0)")

    # sensitivity contrast (forward-only)
    Ls = [2, 5, 10, 20, 40]
    print(f"     sensitivity RNN  {[round(v,3) for v in sensitivity_vs_length('rnn', Ls)]}")
    print(f"     sensitivity LSTM {[round(v,3) for v in sensitivity_vs_length('lstm', Ls)]}")

    # H5 - constructed attention: flat (high) recall across gaps
    att_acc = []
    for gp in gaps:
        Xc, yc = tasks.recall(n_seq=600, length=50, gap=gp, vocab=10, seed=SEED)
        pred, _ = constructed_attention(Xc, gp)
        att_acc.append(accuracy(pred, yc))
    print(f"  H5 attention recall acc by gap = {[round(a,2) for a in att_acc]}  (flat ~1.0)")

    # H6 - scaling: val loss decreases with width
    widths = [2, 4, 8, 16, 32, 64]
    losses = scaling_curve(widths, epochs=250)
    mono = bool(np.all(np.diff(losses) <= 1e-3))
    print(f"  H6 scaling widths {widths} val_loss = {[round(l,3) for l in losses]}  monotone_dec={mono}")
    print("=" * 64)


if __name__ == "__main__":
    selfcheck()
