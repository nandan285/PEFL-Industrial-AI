from opacus.accountants import RDPAccountant

NUM_CLIENTS = 10
BATCH_SIZE = 64
split_size = 60000 // NUM_CLIENTS
sample_rate = BATCH_SIZE / split_size

for noise_scale in [0.3, 0.5, 0.7]:
    accountant = RDPAccountant()
    print(f"\nNOISE_SCALE = {noise_scale}")
    for round_num in range(1, 301):
        accountant.step(noise_multiplier=noise_scale, sample_rate=sample_rate)
        if round_num in [1, 5, 10, 20, 50, 100, 150, 200, 250, 300]:
            eps = accountant.get_epsilon(delta=1e-5)
            print(f"  Round {round_num}: eps = {eps:.4f}")