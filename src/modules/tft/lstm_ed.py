"""LSTM Encoder–Decoder with static-context initialization and gated skip.

Paper §2.5, eqs 20–22.

The encoder processes past observations {ξ̃_{t₀-T}, ..., ξ̃_{t₀}}.
The decoder processes known future inputs {ξ̃_{t₀+1}, ..., ξ̃_{t₀+τ}}.
States are initialized from (c_h, c_c) produced by the static encoder,
so the LSTM begins with asset-specific prior knowledge.

The gated skip (eq 22) prevents information loss through deep recurrence.
"""
import torch
import torch.nn as nn

from .grn import GatedLinearUnit


class LSTMEncoderDecoder(nn.Module):
    """
    Args:
        d:       hidden dimension (input = output = d)
        dropout: applied to LSTM output
    """

    def __init__(self, d: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.encoder = nn.LSTM(d, d, batch_first=True)
        self.decoder = nn.LSTM(d, d, batch_first=True)
        self.glu_enc = GatedLinearUnit(d)
        self.glu_dec = GatedLinearUnit(d)
        self.norm_enc = nn.LayerNorm(d)
        self.norm_dec = nn.LayerNorm(d)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        xi_past: torch.Tensor,
        xi_future: torch.Tensor,
        c_h: torch.Tensor,
        c_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        xi_past:   (B*N, T, d)    — variable-selected past embeddings
        xi_future: (B*N, tau, d)  — variable-selected future embeddings
        c_h:       (B*N, d)       — LSTM hidden state init from static encoder
        c_c:       (B*N, d)       — LSTM cell state init from static encoder

        Returns:
            phi_past:   (B*N, T, d)    — gated skip output for past
            phi_future: (B*N, tau, d)  — gated skip output for future
        """
        # LSTM expects (1, B*N, d) state tensors
        h0 = c_h.unsqueeze(0)   # (1, B*N, d)
        c0 = c_c.unsqueeze(0)   # (1, B*N, d)

        # Encoder — eq 20
        enc_out, (h_enc, c_enc) = self.encoder(xi_past, (h0, c0))
        enc_out = self.dropout(enc_out)

        # Decoder — eq 21, initialized from encoder final state
        dec_out, _ = self.decoder(xi_future, (h_enc, c_enc))
        dec_out = self.dropout(dec_out)

        # Gated skip connection — eq 22
        phi_past = self.norm_enc(xi_past + self.glu_enc(enc_out))
        phi_future = self.norm_dec(xi_future + self.glu_dec(dec_out))

        return phi_past, phi_future
