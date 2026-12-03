import math
import torch

loss_fn = torch.nn.CrossEntropyLoss()


def train_one_round(model, batch, clip_bound=1.0, noise_scale=0.0, num_participants=1):
    """
    Ek client ka ek mini-batch par DP training step (paper ka Algorithm 2):
      1. Har example ka alag gradient nikal ke clip karo (L2 norm <= clip_bound)
      2. Sabko sum karo
      3. Ek baar Gaussian noise add karo: N(0, (clip_bound * noise_scale)^2 / N)

    Ye function model ke weights UPDATE NAHI karta -- sirf clipped+noised
    gradient return karta hai. Weight update sirf global aggregated
    gradient se hoga (main.py mein apply_global_gradients se).
    """
    model.train()
    images, labels = batch
    batch_size = images.size(0)

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    grad_sum = {n: torch.zeros_like(p) for n, p in trainable}

    total_loss = 0.0

    for i in range(batch_size):
        model.zero_grad(set_to_none=True)
        x = images[i:i + 1]
        y = labels[i:i + 1]

        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        total_loss += loss.item()

        # Poore gradient vector (sab layers milaake) ka L2 norm
        sq_sum = 0.0
        for _, p in trainable:
            if p.grad is not None:
                sq_sum += p.grad.detach().pow(2).sum().item()
        example_norm = math.sqrt(sq_sum)
        clip_factor = min(1.0, clip_bound / (example_norm + 1e-6))

        for n, p in trainable:
            if p.grad is not None:
                grad_sum[n] += p.grad.detach() * clip_factor

    
    # <<< YAHAN ASLI NOISE ADD HO RAHA HAI >>>
    noise_std = clip_bound * noise_scale / math.sqrt(max(num_participants, 1))
    if noise_std > 0:
        for n in grad_sum:
            grad_sum[n] += torch.normal(mean=0.0, std=noise_std, size=grad_sum[n].shape)


    model.zero_grad(set_to_none=True)
    return total_loss / batch_size, grad_sum