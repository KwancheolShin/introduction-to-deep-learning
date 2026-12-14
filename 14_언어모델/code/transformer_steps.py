# %% 0. Setup
# Small examples of sections 10 and 11 that can be followed by hand (self-attention, multi-head, KV cache); the other numbers come from lm_tiny.py, gpt_ptb.py and bpe_tokens.py.
#   1. self-attention on "the cat sat": every word is a query (no mask)
#   2. the same with the scores divided by sqrt(d)
#   3. causal mask
#   4. multi-head attention with two heads
#   5. KV cache: generating one word at a time
#   6. backpropagation through the attention weights
#   7. order and position vectors, in detail
import numpy as np

np.set_printoptions(precision=4, suppress=True)

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

# %% 1. Self-attention on "the cat sat" (every word is a query; no mask)
X = np.array([[0., 0.],      # the   (noun-like, verb-like)
              [1., 0.],      # cat
              [0., 1.]])     # sat
W_Q = np.array([[0., 0.],    # noun feature -> looks for nothing in particular
                [2., 0.]])   # verb feature -> looks for the noun feature
W_K = np.eye(2)
W_V = np.eye(2)
Q, K, V = X @ W_Q, X @ W_K, X @ W_V
S = Q @ K.T
A = softmax(S)
O = A @ V
print("Q:\n", Q, "\nK:\n", K, "\nV:\n", V)
print("scores S = Q K^T:\n", S)
print("weights A = softmax(S), row by row:\n", A)
print("outputs O = A V:\n", O)

# %% 2. The same, with the scores divided by sqrt(d)
d = X.shape[1]
A_scaled = softmax(S / np.sqrt(d))
print("S / sqrt(2):\n", S / np.sqrt(d))
print("weights with / sqrt(2):\n", A_scaled)
print("outputs with / sqrt(2):\n", A_scaled @ V)

# %% 3. Causal mask: word i looks only at the words j <= i
mask = np.tril(np.ones((3, 3), dtype=bool))
S_masked = np.where(mask, S, -np.inf)
A_masked = softmax(S_masked)
print("masked scores:\n", S_masked)
print("masked weights:\n", A_masked)
print("masked outputs:\n", A_masked @ V)

# %% 4. Multi-head attention: two heads, each with its own W_Q (no mask)
# head 1: a verb looks for a noun (as above); head 2: a noun looks for a verb
W_Q1 = W_Q
W_Q2 = np.array([[0., 2.],   # noun feature -> looks for the verb feature
                 [0., 0.]])
heads = []
for name, Wq in [("head 1", W_Q1), ("head 2", W_Q2)]:
    Ah = softmax((X @ Wq) @ (X @ W_K).T)
    Oh = Ah @ (X @ W_V)
    heads.append(Oh)
    print(name, "Q:\n", X @ Wq, "\nweights:\n", Ah, "\noutputs:\n", Oh)
O_cat = np.concatenate(heads, axis=1)
print("heads joined (3 x 4):\n", O_cat)
W_O = np.array([[1., 0.],    # an example W_O (4 x 2): add the two heads
                [0., 1.],
                [1., 0.],
                [0., 1.]])
print("joined @ W_O (3 x 2):\n", O_cat @ W_O)

# %% 5. KV cache: generate "the cat sat" one word at a time, keeping the keys and values of earlier words
K_cache, V_cache = np.zeros((0, 2)), np.zeros((0, 2))
for n, x in enumerate(X, start=1):
    q, k, v = x @ W_Q, x @ W_K, x @ W_V        # only the new word is computed
    K_cache = np.vstack([K_cache, k])          # (n, 2): keys of words 1..n
    V_cache = np.vstack([V_cache, v])
    a = softmax(K_cache @ q)                   # n scores: the new query with all stored keys
    print(f"step {n}: q = {q}, scores {K_cache @ q}, weights {a}, output {a @ V_cache}")
print("same as the rows of the masked outputs:\n", A_masked @ V)

# number of scores q_i . k_j per head when the n-th word is made
for n in [3, 64, 1000]:
    print(f"n = {n:4d}: without cache (all rows i <= n again) {n * (n + 1) // 2:7d},  with cache {n:4d}")

# %% 6. Backpropagation through one attention row: check dL/ds_j = a_j (g.v_j - g.o) by finite differences
# row of 'sat' (no mask): scores s, weights a = softmax(s), output o = sum_j a_j v_j.
# Take a loss whose gradient at o is g: L = g . o (any loss looks like this to first order).
s = S[2].copy()
g = np.array([-1.0, 0.5])                      # dL/do: the loss wants o to move in the direction -g
def L_of(s):
    return g @ (softmax(s) @ V)
a = softmax(s); o = a @ V
formula = a * (V @ g - g @ o)
eps = 1e-6
numeric = np.array([(L_of(s + eps * np.eye(3)[j]) - L_of(s - eps * np.eye(3)[j])) / (2 * eps) for j in range(3)])
print("dL/ds by the formula:", formula, " by finite differences:", numeric)
print("g . v_j for the, cat, sat:", V @ g, "  g . o =", g @ o)

# %% 7. Order and position vectors, in detail: the row of 'sat' (the last word, so the causal mask changes nothing)
the, cat, sat = X
P = np.array([[0.5, 0.], [0., 0.5], [-0.5, 0.]])   # position vectors of positions 1, 2, 3 (as in lm_tiny.py, cell 2)
for name, words in [("the cat sat", [the, cat, sat]), ("cat the sat", [cat, the, sat])]:
    for label, Xin in [("no positions", np.array(words)), ("with positions", np.array(words) + P)]:
        q = Xin[2] @ W_Q
        K_, V_ = Xin @ W_K, Xin @ W_V
        s3 = K_ @ q
        a3 = softmax(s3)
        print(f"{name:12s} {label:15s} q_sat {q}, keys {K_.tolist()}, scores {s3}, weights {a3}, output {a3 @ V_}")
