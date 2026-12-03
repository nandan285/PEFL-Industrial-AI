import numpy as np


def ring_mul(a, b, p):
    """
    Multiply two ring elements in R_p = Z_p[X] / (X^d + 1)  (negacyclic
    convolution). This IS what the paper calls Ring-LWE arithmetic --
    not a simplification, just implemented directly instead of via NTT
    (fine for demo-scale dimensions).
    X^d = -1, so when convolution produces a term at power i >= d, it
    wraps around to index (i - d) with a flipped sign.
    """
    d = len(a)
    conv = np.convolve(a.astype(np.int64), b.astype(np.int64))  # length 2d-1
    result = np.zeros(d, dtype=np.int64)
    for i, val in enumerate(conv):
        idx = i % d
        sign = 1 if i < d else -1
        result[idx] += sign * val
    return result % p


def ring_add(a, b, p):
    return (a + b) % p


def sample_uniform_ring(d, p, rng):
    return rng.integers(0, p, size=d, dtype=np.int64)


def sample_gaussian_ring(d, sigma, rng):
    return np.round(rng.normal(0.0, sigma, size=d)).astype(np.int64)


def sample_ternary_ring(d, rng):
    """SV(d) from the paper: entries in {-1,0,1} with P(-1)=1/4, P(0)=1/2, P(1)=1/4."""
    return rng.choice([-1, 0, 1], size=d, p=[0.25, 0.5, 0.25]).astype(np.int64)


class BGVKeys:
    """
    Internal encryption Setup (paper Sec. IV-B, "For internal encryption (RBGV)"):
      1) a <- UN(d, p1);  s, gamma <- GS(d, sigma)
      2) b = a*s + q*gamma   (mod p1)
      3) pk = (a, b)  is public (every participant gets it)
         SKC2 = s     is secret (only the CS gets it -- or optionally
                       delegated to participants, per the paper's "Extension")
    """
    def __init__(self, d, p1, q, sigma, rng, seed=None):
        self.d, self.p1, self.q, self.sigma = d, p1, q, sigma
        r = np.random.default_rng(seed) if seed is not None else rng
        self.a = sample_uniform_ring(d, p1, r)
        self.s = sample_gaussian_ring(d, sigma, r)   # SKC2
        gamma = sample_gaussian_ring(d, sigma, r)
        self.b = ring_add(ring_mul(self.a, self.s, p1), (q * gamma) % p1, p1)  # pk


def bgv_encrypt(gd_message, keys, rng):
    """
    Generation of internal ciphertext (paper Sec. IV-B step 3):
      v <- SV(d);  e0, e1 <- GS(d, sigma)
      c0 = b*v + q*e0 + gd_message   (mod p1)
      c1 = a*v + q*e1                (mod p1)
    gd_message: integer vector, length d, entries taken mod q (the
    plaintext gradient chunk).
    """
    d, p1, q, sigma = keys.d, keys.p1, keys.q, keys.sigma
    v = sample_ternary_ring(d, rng)
    e0 = sample_gaussian_ring(d, sigma, rng)
    e1 = sample_gaussian_ring(d, sigma, rng)

    c0 = (ring_mul(keys.b, v, p1) + (q * e0) % p1 + gd_message) % p1
    c1 = (ring_mul(keys.a, v, p1) + (q * e1) % p1) % p1
    return c0, c1


def bgv_decrypt(c0, c1, keys):
    """
    Decryption of internal ciphertext, applied directly to an AGGREGATED
    (summed) ciphertext -- BGV is additively homomorphic, so this recovers
    sum(gd_i) in one shot once c0/c1 are the *sums* over all participants.
        gd = (c0 - s*c1) mod p1, then reduced mod q
    """
    p1, q, s = keys.p1, keys.q, keys.s
    raw = (c0 - ring_mul(s, c1, p1)) % p1
    return raw % q


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    d = 32
    q = 10000              # plaintext modulus (gradient values live in [0, q))
    # IMPORTANT: p1 must be an exact multiple of q. Reducing a possibly-
    # negative value V = q*noise + gd modulo p1 (nonnegative representative)
    # only preserves "V mod q" correctly if p1 is itself a multiple of q --
    # otherwise the wraparound corrupts the plaintext residue.
    p1 = q * 4096           # ciphertext modulus, generous headroom for noise
    keys = BGVKeys(d=d, p1=p1, q=q, sigma=3.0, rng=rng, seed=0)

    # --- Test 1: single ciphertext round-trip ---
    msg = rng.integers(0, q, size=d).astype(np.int64)
    c0, c1 = bgv_encrypt(msg, keys, rng)
    recovered = bgv_decrypt(c0, c1, keys)
    print("Single-message test:")
    print("original :", msg[:8])
    print("recovered:", recovered[:8])
    assert np.array_equal(msg, recovered), "Single BGV round-trip failed!"
    print("✅ Single ciphertext round-trip OK\n")

    # --- Test 2: additive homomorphism (this is what makes aggregation work) ---
    N = 3
    messages = [rng.integers(0, q, size=d).astype(np.int64) for _ in range(N)]
    true_sum = sum(messages) % q

    c0_list, c1_list = [], []
    for m in messages:
        c0i, c1i = bgv_encrypt(m, keys, rng)
        c0_list.append(c0i); c1_list.append(c1i)

    c0_sum = sum(c0_list) % p1
    c1_sum = sum(c1_list) % p1
    recovered_sum = bgv_decrypt(c0_sum, c1_sum, keys)

    print("Additive homomorphism test (3 participants):")
    print("true sum(mod q)     :", true_sum[:8])
    print("recovered sum(mod q):", recovered_sum[:8])
    assert np.array_equal(true_sum, recovered_sum), "BGV homomorphic sum failed!"
    print("✅ BGV additive homomorphism verified — this is exactly what lets")
    print("   the CS decrypt the SUM of all participants' gradients at once.")