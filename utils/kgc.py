import numpy as np


class KGC:
    """
    Key Generation Center -- Setup phase for BOTH layers (paper Sec. IV-B):
      - internal (BGV) layer: shared pk=(a,b), CS-only SKC2=s
      - external (A-LWE) layer: shared A/G, per-participant s_i, CS-only SK_C1
    Trusted, runs once, never involved again.
    """

    def __init__(self, num_participants, bgv_dim, bgv_q, outer_lwe_dim,
                 sigma=3.0, seed=None):
        """
        num_participants (N)
        bgv_dim (d):        ring dimension for the internal BGV layer
        bgv_q:               BGV plaintext modulus (gradient values live in [0,q))
        outer_lwe_dim (n):   LWE security parameter for the OUTER A-LWE layer
        sigma:                Gaussian width, reused for all noise sampling
        """
        self.N = num_participants
        self.d = bgv_dim
        self.q = bgv_q
        self.sigma = sigma
        rng = np.random.default_rng(seed)
        self._rng = rng

        # ---- Internal (BGV) layer keys: shared pk, CS-only SKC2 ----
        # NOTE: q and the multiplier below are both powers of two, so
        # bgv_p1 is itself an exact power of two. This lets the OUTER
        # layer's modulus be set EQUAL to bgv_p1 (see below) -- this is
        # what guarantees "sum mod p_outer, then mod p1" gives the exact
        # same answer as "sum mod p1" directly (no cross-modulus wraparound).
        assert (bgv_q & (bgv_q - 1)) == 0, "bgv_q must be a power of two"
        self.bgv_p1 = bgv_q * 4096          # still an exact multiple of q
        self.bgv_a = rng.integers(0, self.bgv_p1, size=self.d, dtype=np.int64)
        self.bgv_s = np.round(rng.normal(0.0, sigma, size=self.d)).astype(np.int64)   # SKC2
        gamma = np.round(rng.normal(0.0, sigma, size=self.d)).astype(np.int64)
        self.bgv_b = (self._ring_mul(self.bgv_a, self.bgv_s, self.bgv_p1)
                      + (self.q * gamma) % self.bgv_p1) % self.bgv_p1

        # ---- External (A-LWE) layer keys ----
        # The message embedded per A-LWE sample is one participant's BGV
        # ciphertext pair (c0, c1), each length d -> kappa = 2*d slots.
        self.kappa = 2 * self.d
        self.l = int(round(np.log2(self.bgv_p1)))     # exact since bgv_p1 is a power of two
        self.p = 1 << self.l                           # outer modulus == bgv_p1 exactly
        assert self.p == self.bgv_p1, "outer modulus must equal bgv_p1 exactly"
        self.tau = self.kappa * self.l
        self.n = outer_lwe_dim

        self.A = rng.integers(0, self.p, size=(self.n, self.tau), dtype=np.int64)
        self.g = (1 << np.arange(self.l)).astype(np.int64)
        self.G = np.zeros((self.kappa, self.tau), dtype=np.int64)
        for j in range(self.kappa):
            self.G[j, j * self.l:(j + 1) * self.l] = self.g

        self._participant_keys = [
            np.round(rng.normal(0.0, sigma, size=self.n)).astype(np.int64) % self.p
            for _ in range(self.N)
        ]
        self.SK_C1 = (-sum(self._participant_keys)) % self.p

    @staticmethod
    def _ring_mul(a, b, p):
        d = len(a)
        conv = np.convolve(a.astype(np.int64), b.astype(np.int64))
        result = np.zeros(d, dtype=np.int64)
        for i, val in enumerate(conv):
            idx = i % d
            sign = 1 if i < d else -1
            result[idx] += sign * val
        return result % p

    # ---- distribution API ----
    def get_bgv_public_key(self):
        return {"a": self.bgv_a, "b": self.bgv_b, "p1": self.bgv_p1,
                "q": self.q, "d": self.d, "sigma": self.sigma}

    def get_bgv_secret_key(self):
        """CS-only. (Or delegate to participants per the paper's 'Extension'.)"""
        return {"s": self.bgv_s, "p1": self.bgv_p1, "q": self.q}

    def get_outer_params(self):
        return {"A": self.A, "G": self.G, "g": self.g, "p": self.p, "l": self.l,
                "n": self.n, "kappa": self.kappa, "tau": self.tau, "sigma": self.sigma}

    def get_participant_key(self, i):
        return self._participant_keys[i]

    def get_cs_key(self):
        return self.SK_C1


if __name__ == "__main__":
    kgc = KGC(num_participants=3, bgv_dim=32, bgv_q=8192, outer_lwe_dim=64, sigma=3.0, seed=0)
    print("BGV p1 =", kgc.bgv_p1, " outer p (2^l) =", kgc.p, " l =", kgc.l)
    print("outer kappa (=2*d) =", kgc.kappa, " tau =", kgc.tau)

    s = [kgc.get_participant_key(i) for i in range(3)]
    check = (sum(s) + kgc.get_cs_key()) % kgc.p
    assert np.all(check == 0)
    print("✅ KGC (both layers) key relationship verified.")