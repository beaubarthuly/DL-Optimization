"""Cross-modal contrastive loss — Stage 2 component.

Paper §8.2, eq 75.

InfoNCE: modality tokens from the SAME asset should be more similar to each
other than to tokens from DIFFERENT assets.

L_contrastive = -1/N * Σ_i log [exp(sim(m^(1)_i, m^(2)_i) / τ_c) /
                                  Σ_j exp(sim(m^(1)_i, m^(2)_j) / τ_c)]
"""
import torch
import torch.nn.functional as F


def contrastive_loss(
    m1: torch.Tensor,
    m2: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    m1: (B, N, d) — modality 1 tokens
    m2: (B, N, d) — modality 2 tokens
    temperature: τ_c

    Returns scalar loss.
    """
    B, N, d = m1.shape
    # Normalize for cosine similarity
    m1 = F.normalize(m1, dim=-1)  # (B, N, d)
    m2 = F.normalize(m2, dim=-1)

    # Similarity matrix: (B, N, N) — sim(m1_i, m2_j) for all i, j
    sim = torch.bmm(m1, m2.transpose(1, 2)) / temperature  # (B, N, N)

    # Diagonal entries are positives (same asset)
    labels = torch.arange(N, device=m1.device).unsqueeze(0).expand(B, -1)  # (B, N)

    loss = F.cross_entropy(sim.reshape(B * N, N), labels.reshape(B * N))
    return loss
