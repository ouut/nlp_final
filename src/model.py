"""Transformer (encoder-decoder) implemented from scratch with PyTorch.

Implements the architecture of "Attention Is All You Need" using only
low-level nn.Module building blocks (nn.Linear, nn.Embedding, nn.LayerNorm,
nn.Dropout) -- no nn.Transformer* layers, no high-level trainers.

Components:
    PositionalEncoding   -- sinusoidal position embeddings
    MultiHeadAttention   -- scaled dot-product attention, multiple heads
    FeedForward          -- position-wise two-layer MLP
    EncoderBlock / DecoderBlock -- pre-LN residual blocks
    Transformer          -- full model + beam-search generation
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encodings (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len).unsqueeze(1)          # [max_len, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))            # [1, max_len, d]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention with h parallel heads."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """mask: broadcastable to [bsz, n_heads, q_len, k_len] (0 = masked)."""
        bsz, q_len, _ = q.size()
        k_len = k.size(1)

        def project(x: torch.Tensor, w: nn.Linear) -> torch.Tensor:
            # Use x's own batch dim: q, k, v may come from different batch
            # sizes in beam search (q = beams, k/v = single source memory).
            b = x.size(0)
            return w(x).view(b, -1, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = project(q, self.w_q), project(k, self.w_k), project(v, self.w_v)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)  # [b,h,q,k]
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = self.dropout(F.softmax(scores, dim=-1))

        out = attn @ v                                  # [b,h,q,d_head]
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.w_o(out)


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderBlock(nn.Module):
    """Pre-LN encoder block: self-attention + feed-forward, residuals."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(
        self, x: torch.Tensor, src_mask: torch.Tensor | None
    ) -> torch.Tensor:
        x = x + self.self_attn(self.ln1(x), self.ln1(x), self.ln1(x), src_mask)
        x = x + self.ff(self.ln2(x))
        return x


class DecoderBlock(nn.Module):
    """Pre-LN decoder block: causal self-attn + cross-attn + feed-forward."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln3 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor | None,
        tgt_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.ln1(x), self.ln1(x), self.ln1(x), tgt_mask)
        x = x + self.cross_attn(self.ln2(x), memory, memory, src_mask)
        x = x + self.ff(self.ln3(x))
        return x


class Transformer(nn.Module):
    """Encoder-decoder Transformer for sequence-to-sequence translation."""

    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 256,
        n_layers: int = 3,
        n_heads: int = 8,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 128,
    ):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=0)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=0)
        self.embed_scale = math.sqrt(d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        self.encoder = nn.ModuleList(
            EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.decoder = nn.ModuleList(
            DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        )
        self.final_ln = nn.LayerNorm(d_model)
        # Weight tying between target embedding and output projection.
        self.output_proj = nn.Linear(d_model, tgt_vocab, bias=False)
        self.output_proj.weight = self.tgt_embed.weight

        self._init_params()

    def _init_params(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(
        self, src: torch.Tensor, src_mask: torch.Tensor | None
    ) -> torch.Tensor:
        x = self.pos_enc(self.src_embed(src) * self.embed_scale)
        for block in self.encoder:
            x = block(x, src_mask)
        return x

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor | None,
        tgt_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = self.pos_enc(self.tgt_embed(tgt) * self.embed_scale)
        for block in self.decoder:
            x = block(x, memory, src_mask, tgt_mask)
        return self.final_ln(x)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        tgt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced forward pass; returns logits over the target vocab."""
        memory = self.encode(src, src_mask)
        out = self.decode(tgt, memory, src_mask, tgt_mask)
        return self.output_proj(out)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    @staticmethod
    def causal_mask(tgt_len: int, device: torch.device) -> torch.Tensor:
        """Lower-triangular mask [tgt_len, tgt_len] (1 = keep)."""
        return torch.tril(torch.ones(tgt_len, tgt_len, device=device)).unsqueeze(0).unsqueeze(0)

    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None,
        max_len: int,
        bos: int,
        eos: int,
    ) -> torch.Tensor:
        """Greedy autoregressive decoding for a batch of source sequences."""
        memory = self.encode(src, src_mask)
        bsz = src.size(0)
        device = src.device
        ys = torch.full((bsz, 1), bos, dtype=torch.long, device=device)
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        for _ in range(max_len):
            tgt_mask = self.causal_mask(ys.size(1), device)
            # decode() returns pre-projection hidden states; map them to
            # vocabulary logits before choosing the next token.
            logits = self.output_proj(
                self.decode(ys, memory, src_mask, tgt_mask)[:, -1]
            )
            next_tok = logits.argmax(-1)
            next_tok = torch.where(finished, torch.tensor(0, device=device), next_tok)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished |= next_tok == eos
            if finished.all():
                break
        return ys

    @torch.no_grad()
    def beam_search(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None,
        max_len: int,
        bos: int,
        eos: int,
        pad: int,
        beam_size: int = 4,
        length_penalty: float = 0.6,
    ) -> torch.Tensor:
        """Beam-search decoding for a single source sequence.

        Returns the best hypothesis as a [1, seq_len] tensor.
        """
        memory = self.encode(src, src_mask)                # [1, slen, d]
        bsz = beam_size
        device = src.device
        # Every beam attends to the same encoded source.
        memory = memory.expand(bsz, -1, -1)                # [bsz, slen, d]
        if src_mask is not None:
            src_mask = src_mask.expand(bsz, -1, -1, -1)

        # beams: [beam_size, cur_len]; scores: [beam_size]
        beams = torch.full((bsz, 1), bos, dtype=torch.long, device=device)
        scores = torch.full((bsz,), float("-inf"), device=device)
        scores[0] = 0.0
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)

        for step in range(max_len):
            cur_len = beams.size(1)
            tgt_mask = self.causal_mask(cur_len, device)
            # decode() returns pre-projection hidden states; map them to
            # vocabulary logits before scoring the next token.
            logits = self.output_proj(
                self.decode(beams, memory, src_mask, tgt_mask)[:, -1]
            )  # [b, V]
            log_probs = F.log_softmax(logits, dim=-1)
            # Beams that already ended can only extend with <pad>.
            log_probs = log_probs.masked_fill(finished.unsqueeze(1), float("-inf"))
            log_probs[:, pad] = log_probs[:, pad].masked_fill(finished, 0.0)

            # Length penalty applied to the accumulated score.
            lp = ((5.0 + step) / 6.0) ** length_penalty
            cand_scores = (scores.unsqueeze(1) + log_probs) / lp           # [b, V]
            flat_scores, flat_idx = cand_scores.view(-1).topk(bsz)
            prev_beam = flat_idx // log_probs.size(1)
            next_tok = flat_idx % log_probs.size(1)

            beams = torch.cat([beams[prev_beam], next_tok.unsqueeze(1)], dim=1)
            scores = flat_scores * lp
            finished = finished[prev_beam] | (next_tok == eos)
            if finished.all():
                break

        best = beams[scores.argmax()]
        return best.unsqueeze(0)
