# %% 0. Setup
# Small examples that can be followed by hand; every number of these examples in the notes comes from this file.
#   1. self-attention built step by step on "the cat sat": average -> similarity -> query/key -> value
#   2. self-attention does not see the order of the words; adding position vectors fixes it
#   3. softmax with temperature
#   4. LayerNorm of one vector
#   5. why the attention scores are divided by sqrt(d)
#   6. top-k and top-p sampling
#   7. sinusoidal position vectors (figure: ../figures/sinusoidal_positions.png)
import numpy as np

np.set_printoptions(precision=4, suppress=True)

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

# %% 1. Self-attention, step by step, on "the cat sat"
# word vectors with two features: (noun-like, verb-like)
X = np.array([[0., 0.],      # the
              [1., 0.],      # cat
              [0., 1.]])     # sat
causal = np.tril(np.ones((3, 3), dtype=bool))    # word i may look at the words j <= i

# step 1: plain average of the words up to i
A_avg = causal / causal.sum(axis=1, keepdims=True)
print("step 1, averaging weights:\n", A_avg)
print("step 1, outputs A X:\n", A_avg @ X)

# step 2: weights from similarity x_i . x_j (softmax over j <= i)
S_sim = np.where(causal, X @ X.T, -np.inf)
A_sim = softmax(S_sim)
print("step 2, similarity scores:\n", S_sim)
print("step 2, weights:\n", A_sim)

# step 3: separate query and key; a verb looks for a noun
W_Q = np.array([[0., 0.],    # noun feature -> looks for nothing in particular
                [2., 0.]])   # verb feature -> looks for the noun feature
W_K = np.eye(2)              # key = the word's own features
Q, K = X @ W_Q, X @ W_K
S_qk = np.where(causal, Q @ K.T, -np.inf)
A_qk = softmax(S_qk)
print("step 3, Q:\n", Q)
print("step 3, scores Q K^T:\n", S_qk)
print("step 3, weights:\n", A_qk)

# step 4: values (here W_V = identity: pass on the word's features)
W_V = np.eye(2)
O = A_qk @ (X @ W_V)
print("step 4, outputs A V:\n", O)

# %% 2. The order of the earlier words is invisible -- unless position vectors are added
def attention(X):
    S = np.where(causal, (X @ W_Q) @ (X @ W_K).T, -np.inf)
    return softmax(S) @ (X @ W_V)

the, cat, sat = X
print("output at 'sat':  'the cat sat'", attention(np.array([the, cat, sat]))[2],
      "  'cat the sat'", attention(np.array([cat, the, sat]))[2])
P = np.array([[0.5, 0.], [0., 0.5], [-0.5, 0.]])   # position vectors of positions 1, 2, 3
print("inputs with positions, 'the cat sat':\n", np.array([the, cat, sat]) + P)
print("inputs with positions, 'cat the sat':\n", np.array([cat, the, sat]) + P)
print("output at 'sat' with positions:  'the cat sat'", attention(np.array([the, cat, sat]) + P)[2],
      "  'cat the sat'", attention(np.array([cat, the, sat]) + P)[2])

# %% 3. Softmax with temperature
z = np.array([2.0, 1.0, 0.0])
for tau in [0.5, 1.0, 2.0]:
    print(f"temperature {tau}: p = {softmax(z / tau)}")

# %% 4. LayerNorm of one vector (without the learned scale and shift)
x = np.array([1.0, 2.0, 3.0, 6.0])
mu, var = x.mean(), x.var()
print(f"x = {x}, mean {mu}, variance {var}, LayerNorm(x) = {(x - mu) / np.sqrt(var)}")

# %% 5. Why the scores are divided by sqrt(d)
# q and k with independent components of mean 0 and variance 1: q . k has variance d.
rng = np.random.default_rng(0)
for d in [4, 64, 1024]:
    q = rng.standard_normal((2000, 1, d))
    k = rng.standard_normal((2000, 10, d))        # 10 keys for every query
    s = (q * k).sum(axis=-1)                      # (2000, 10) scores
    print(f"d = {d:4d}: std of q.k = {s.std():6.2f} (sqrt(d) = {np.sqrt(d):5.2f}); "
          f"mean of the largest weight over 10 keys: without /sqrt(d) {softmax(s).max(axis=1).mean():.3f}, "
          f"with /sqrt(d) {softmax(s / np.sqrt(d)).max(axis=1).mean():.3f}")

# %% 6. Top-k and top-p (nucleus) sampling: keep only the likely words, then renormalize
p = softmax(np.array([3.0, 2.5, 2.0, 1.0, 0.5, 0.0, -1.0]))
print("p =", p)
k = 3
p_topk = np.where(p >= np.sort(p)[-k], p, 0.0)
print(f"top-k (k = {k}):", p_topk / p_topk.sum())
order = np.argsort(-p)
cum = np.cumsum(p[order])
keep = order[:np.searchsorted(cum, 0.9) + 1]      # the fewest words whose total reaches 0.9
p_topp = np.zeros_like(p); p_topp[keep] = p[keep]
print("cumulative p (sorted):", cum)
print("top-p (p = 0.9):", p_topp / p_topp.sum())

# %% 7. Sinusoidal position vectors (the original Transformer); positions are counted from 1, as in the notes
def sinusoidal(n_pos, d):
    pos = np.arange(1, n_pos + 1)[:, None]          # positions t = 1, ..., n_pos
    i = np.arange(0, d, 2)[None, :]
    P = np.zeros((n_pos, d))
    P[:, 0::2] = np.sin(pos / 10000 ** (i / d))
    P[:, 1::2] = np.cos(pos / 10000 ** (i / d))
    return P

print("positions 1-3, d = 4:\n", sinusoidal(3, 4))
P = sinusoidal(100, 64)
print("p_t . p_(t+k) for t = 1, 11, 51:")
for k in [1, 5, 20]:
    print(f"  k = {k:2d}:", [round(float(P[t - 1] @ P[t - 1 + k]), 4) for t in (1, 11, 51)])

import matplotlib.pyplot as plt
# one row per position, as the word vectors are stacked as rows of X in the notes
fig, ax = plt.subplots(figsize=(5.2, 4.4))
im = ax.imshow(sinusoidal(60, 64), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, extent=(-0.5, 63.5, 60.5, 0.5))
ax.set_xlabel("component of p_t"); ax.set_ylabel("position t (row p_t)")
fig.colorbar(im, ax=ax, fraction=0.03)
fig.tight_layout(); fig.savefig("../figures/sinusoidal_positions.png", dpi=150)
