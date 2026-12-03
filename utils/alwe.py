import numpy as np


def gadget_sample_vector(v, l, sigma, rng):
    """
    Algorithm 1, VECTORIZED across all kappa entries of v at once.
    (Same math as before -- each entry still gets an independent l-step
    randomized binary decomposition -- but the l-step recursion now runs
    as numpy array ops over the whole message vector, instead of a Python
    loop per scalar. This is the main speed win needed for real gradients.)

    Returns e, shape (kappa * l,) -- laid out as [digit-0 of every entry,
    digit-1 of every entry, ...] transposed to match the gadget matrix G's
    block-diagonal layout (see kgc.py: G's column blocks are per-entry).
    """
    kappa = len(v)
    x = np.asarray(v, dtype=np.int64).copy()
    t = np.zeros((kappa, l), dtype=np.int64)   # t[:, k] = digit k for every entry
    for k in range(l):
        z = np.round(rng.normal(0.0, sigma, size=kappa)).astype(np.int64)
        mismatch = (z - x) % 2 != 0
        z[mismatch] += 1
        t[:, k] = z
        x = (x - z) // 2
    return t.reshape(-1)   # flatten to length kappa*l, matching G's column order


def encrypt(v, s_i, params, rng):
    """One participant's A-LWE ciphertext for message vector v (length kappa)."""
    A, p, l = params["A"], params["p"], params["l"]
    e = gadget_sample_vector(v, l, params["sigma"], rng)
    c_i = (s_i @ A + e) % p
    return c_i


def aggregate(ciphertexts, p):
    c_sum = np.zeros_like(ciphertexts[0])
    for c in ciphertexts:
        c_sum = (c_sum + c) % p
    return c_sum


def decrypt_sum(c_sum, SK_C1, params):
    A, G, p = params["A"], params["G"], params["p"]
    e_sum = (c_sum + SK_C1 @ A) % p
    v_sum = (G @ e_sum) % p
    return v_sum