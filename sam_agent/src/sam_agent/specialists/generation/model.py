"""Inference-only architecture required by the released SAM-GPT weights."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, embedding_size: int, heads: int, sequence_length: int):
        super().__init__()
        self.key = nn.Linear(embedding_size, embedding_size)
        self.query = nn.Linear(embedding_size, embedding_size)
        self.value = nn.Linear(embedding_size, embedding_size)
        self.attn_drop = nn.Dropout(0.1)
        self.resid_drop = nn.Dropout(0.1)
        self.proj = nn.Linear(embedding_size, embedding_size)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(sequence_length, sequence_length)).view(
                1, 1, sequence_length, sequence_length
            ),
        )
        self.n_head = heads

    def forward(self, x):
        batch, length, channels = x.size()
        key = self.key(x).view(batch, length, self.n_head, channels // self.n_head)
        query = self.query(x).view(batch, length, self.n_head, channels // self.n_head)
        value = self.value(x).view(batch, length, self.n_head, channels // self.n_head)
        key, query, value = (
            key.transpose(1, 2),
            query.transpose(1, 2),
            value.transpose(1, 2),
        )
        attention = (query @ key.transpose(-2, -1)) / math.sqrt(key.size(-1))
        attention = attention.masked_fill(
            self.mask[:, :, :length, :length] == 0, float("-inf")
        )
        attention = F.softmax(attention, dim=-1)
        output = self.attn_drop(attention) @ value
        output = output.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.resid_drop(self.proj(output))


class Block(nn.Module):
    def __init__(self, embedding_size: int, heads: int, sequence_length: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(embedding_size)
        self.ln2 = nn.LayerNorm(embedding_size)
        self.attn = CausalSelfAttention(embedding_size, heads, sequence_length)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_size, 4 * embedding_size),
            nn.GELU(),
            nn.Linear(4 * embedding_size, embedding_size),
            nn.Dropout(0.1),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class ScaffoldConditionedGPT(nn.Module):
    """Fixed 8-layer configuration used by the released 117-token model."""

    vocab_size = 117
    block_size = 100
    scaffold_length = 100

    def __init__(self):
        super().__init__()
        embedding_size = 256
        self.pos_emb = nn.Parameter(torch.zeros(1, self.block_size, embedding_size))
        self.tok_emb = nn.Embedding(self.vocab_size, embedding_size)
        self.type_emb = nn.Embedding(2, embedding_size)
        self.drop = nn.Dropout(0.1)
        self.blocks = nn.Sequential(
            *[
                Block(
                    embedding_size,
                    heads=8,
                    sequence_length=self.block_size + self.scaffold_length,
                )
                for _ in range(8)
            ]
        )
        self.ln_f = nn.LayerNorm(embedding_size)
        self.head = nn.Linear(embedding_size, self.vocab_size, bias=False)

    def forward(self, tokens, scaffold):
        batch, length = tokens.size()
        if length > self.block_size:
            raise ValueError("Token sequence exceeds the SAM-GPT block size")
        token_type = self.type_emb(
            torch.ones((batch, length), dtype=torch.long, device=tokens.device)
        )
        token_state = (
            self.tok_emb(tokens) + self.pos_emb[:, :length, :] + token_type
        )
        scaffold_type = self.type_emb(
            torch.zeros((batch, 1), dtype=torch.long, device=tokens.device)
        )
        scaffold_state = self.tok_emb(scaffold) + scaffold_type
        state = self.drop(torch.cat([scaffold_state, token_state], dim=1))
        state = self.blocks(state)
        state = self.ln_f(state)
        return self.head(state[:, self.scaffold_length :, :])


@torch.no_grad()
def sample_tokens(model, prefix, scaffold, steps: int = 100, top_k: int = 10):
    model.eval()
    tokens = prefix
    for _ in range(steps):
        conditioned = tokens[:, -model.block_size :]
        logits = model(conditioned, scaffold)[:, -1, :]
        values, _ = torch.topk(logits, top_k)
        logits[logits < values[:, [-1]]] = -float("inf")
        probabilities = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1)
        tokens = torch.cat((tokens, next_token), dim=1)
    return tokens
