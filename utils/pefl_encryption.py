import numpy as np
from utils.kgc import KGC
from utils.bgv import bgv_encrypt, bgv_decrypt


class _KeysAdapter:
    def __init__(self, pk, sk=None):
        self.a, self.b, self.p1, self.q, self.d, self.sigma = (
            pk["a"], pk["b"], pk["p1"], pk["q"], pk["d"], pk["sigma"])
        self.s = sk["s"] if sk is not None else None


class PEFLCrypto:
    """
    Drop-in replacement for utils/encryption.py + utils/secure_fedavg.py,
    implementing the paper's actual 2-layer BGV+A-LWE scheme (per-participant
    keys, aggregator-oblivious CS) instead of single shared-key TenSEAL BFV.

    Handles chunking automatically: any flat int64 gradient vector, of any
    length, gets split into chunks of `d` values, each independently
    BGV-encrypted then A-LWE-embedded. Signed values are supported via
    centered mod-q encoding.
    """

    def __init__(self, num_participants, q_bits=24, bgv_dim=64,
                 outer_lwe_dim=64, sigma=3.0, seed=None):
        """
        q_bits:  plaintext modulus q = 2^q_bits. Must be big enough that
                 SUM across all participants of (SCALE * clipped+noised
                 gradient value) never exceeds q/2 in absolute value, or
                 you'll get silent wraparound (wrong decrypted values).
                 See `recommended_q_bits()` below to size this from your
                 config.py constants.
        bgv_dim (d): how many gradient values one BGV ciphertext covers.
                 Bigger d = fewer chunks (faster) but bigger A matrix per
                 chunk (each chunk's A-LWE call gets slower). 32-128 is a
                 reasonable range to start with.
        """
        self.q = 1 << q_bits
        self.d = bgv_dim
        self.N = num_participants
        self.kgc = KGC(num_participants=num_participants, bgv_dim=bgv_dim,
                        bgv_q=self.q, outer_lwe_dim=outer_lwe_dim,
                        sigma=sigma, seed=seed)
        self.bgv_pk = self.kgc.get_bgv_public_key()
        self.bgv_sk = self.kgc.get_bgv_secret_key()
        self.outer_params = self.kgc.get_outer_params()
        self._enc_keys = _KeysAdapter(self.bgv_pk)
        self._dec_keys = _KeysAdapter(self.bgv_pk, self.bgv_sk)

    @staticmethod
    def recommended_q_bits(clip_bound, noise_scale, num_clients, scale_factor,
                        batch_size, safety_margin_sigmas=8):
        noise_std_per_client = clip_bound * noise_scale / np.sqrt(num_clients)
        # worst case: entire batch's clip budget concentrated on one parameter
        max_signal_per_client = batch_size * clip_bound
        max_abs_per_client = max_signal_per_client + safety_margin_sigmas * noise_std_per_client
        max_abs_summed = max_abs_per_client * num_clients
        max_scaled = max_abs_summed * scale_factor
        bits = int(np.ceil(np.log2(2 * max_scaled))) + 1
        return max(bits, 16)

    # ---- encoding helpers (signed <-> mod q) ----
    def _encode(self, int_tensor_flat):
        """Signed int64 values -> nonnegative residues mod q."""
        return np.asarray(int_tensor_flat, dtype=np.int64) % self.q

    def _decode(self, residues):
        """Nonnegative residues mod q -> signed values (centered representation)."""
        residues = np.asarray(residues, dtype=np.int64) % self.q
        signed = np.where(residues > self.q // 2, residues - self.q, residues)
        return signed

    def _chunks(self, flat_len):
        """(start, end) index pairs covering flat_len in steps of self.d."""
        idx = list(range(0, flat_len, self.d))
        return [(i, min(i + self.d, flat_len)) for i in idx]

    def encrypt_gradient_dict(self, grad_dict_int64, participant_idx, rng):
        """
        grad_dict_int64: {param_name: torch.LongTensor} -- already fixed-
                          point scaled (e.g. round(grad * config.SCALE)).
        Returns a picklable-ish structure: {param_name: {"shape":..., "chunks": [outer_ciphertexts...]}}
        """
        s_i = self.kgc.get_participant_key(participant_idx)
        out = {}
        for name, tensor in grad_dict_int64.items():
            flat = tensor.detach().cpu().numpy().reshape(-1).astype(np.int64)
            shape = tuple(tensor.shape)
            chunk_ciphers = []
            for start, end in self._chunks(len(flat)):
                piece = flat[start:end]
                if len(piece) < self.d:
                    piece = np.pad(piece, (0, self.d - len(piece)))
                msg = self._encode(piece)
                c0, c1 = bgv_encrypt(msg, self._enc_keys, rng)
                v_outer = np.concatenate([c0, c1])
                c_outer = (s_i @ self.outer_params["A"] +
                           self._gadget(v_outer)) % self.outer_params["p"]
                chunk_ciphers.append(c_outer)
            out[name] = {"shape": shape, "n_elements": len(flat), "chunks": chunk_ciphers}
        return out

    def _gadget(self, v):
        from utils.alwe import gadget_sample_vector
        return gadget_sample_vector(v, self.outer_params["l"], self.outer_params["sigma"],
                                     np.random.default_rng())

    def aggregate_and_decrypt(self, participant_encrypted_dicts):
        """
        participant_encrypted_dicts: list (length N) of outputs from
        encrypt_gradient_dict(), one per participant.
        Returns {param_name: np.ndarray float64} = SUM of all participants'
        original (unscaled-back) integer gradients, reshaped to the
        original parameter shape. (Division by N / by SCALE happens in
        main.py, same as before -- this function mirrors what
        decrypt_tensor() used to return.)
        """
        names = participant_encrypted_dicts[0].keys()
        result = {}
        for name in names:
            shape = participant_encrypted_dicts[0][name]["shape"]
            n_elements = participant_encrypted_dicts[0][name]["n_elements"]
            n_chunks = len(participant_encrypted_dicts[0][name]["chunks"])
            recovered_flat = np.zeros(n_chunks * self.d, dtype=np.int64)

            for c_idx in range(n_chunks):
                outer_ciphers = [pd[name]["chunks"][c_idx] for pd in participant_encrypted_dicts]
                c_sum_outer = np.zeros_like(outer_ciphers[0])
                for c in outer_ciphers:
                    c_sum_outer = (c_sum_outer + c) % self.outer_params["p"]

                SK_C1 = self.kgc.get_cs_key()
                A, G, p = self.outer_params["A"], self.outer_params["G"], self.outer_params["p"]
                e_sum = (c_sum_outer + SK_C1 @ A) % p
                v_sum = (G @ e_sum) % p

                d = self.d
                C0_sum, C1_sum = v_sum[:d] % self.bgv_pk["p1"], v_sum[d:] % self.bgv_pk["p1"]
                gd_sum_mod_q = bgv_decrypt(C0_sum, C1_sum, self._dec_keys)
                gd_sum = self._decode(gd_sum_mod_q)  # back to signed

                recovered_flat[c_idx * d:(c_idx + 1) * d] = gd_sum

            result[name] = recovered_flat[:n_elements].reshape(shape).astype(np.float64)
        return result