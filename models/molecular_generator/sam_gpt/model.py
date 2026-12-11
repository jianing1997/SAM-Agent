"""Scaffold-conditioned GPT architecture used for generator training and inference."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 117
    block_size: int = 100
    scaffold_length: int = 100
    layers: int = 8
    heads: int = 8
    embedding_size: int = 256
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        if config.embedding_size % config.heads:
            raise ValueError("embedding_size must be divisible by heads")
        self.key = nn.Linear(config.embedding_size, config.embedding_size)
        self.query = nn.Linear(config.embedding_size, config.embedding_size)
        self.value = nn.Linear(config.embedding_size, config.embedding_size)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)
        self.proj = nn.Linear(config.embedding_size, config.embedding_size)
        sequence_length = config.block_size + config.scaffold_length
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(sequence_length, sequence_length)).view(
                1, 1, sequence_length, sequence_length
            ),
        )
        self.heads = config.heads

    def forward(self, x):
        batch, length, channels = x.size()
        key = self.key(x).view(batch, length, self.heads, channels // self.heads)
        query = self.query(x).view(batch, length, self.heads, channels // self.heads)
        value = self.value(x).view(batch, length, self.heads, channels // self.heads)
        key, query, value = (
            key.transpose(1, 2),
            query.transpose(1, 2),
            value.transpose(1, 2),
        )
        attention = (query @ key.transpose(-2, -1)) / math.sqrt(key.size(-1))
        attention = attention.masked_fill(
            self.mask[:, :, :length, :length] == 0, float("-inf")
        )
        attention = self.attn_drop(F.softmax(attention, dim=-1))
        output = attention @ value
        output = output.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.resid_drop(self.proj(output))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.embedding_size)
        self.ln2 = nn.LayerNorm(config.embedding_size)
        # Keep the historical attribute name because it is part of the released
        # checkpoint state-dict keys (for example, blocks.0.attn.key.weight).
        self.attn = CausalSelfAttention(config)
        self.mlp = nn.Sequential(
            nn.Linear(config.embedding_size, 4 * config.embedding_size),
            nn.GELU(),
            nn.Linear(4 * config.embedding_size, config.embedding_size),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class ScaffoldConditionedGPT(nn.Module):
    def __init__(self, config: GPTConfig | None = None):
        super().__init__()
        self.config = config or GPTConfig()
        c = self.config
        self.pos_emb = nn.Parameter(torch.zeros(1, c.block_size, c.embedding_size))
        self.tok_emb = nn.Embedding(c.vocab_size, c.embedding_size)
        self.type_emb = nn.Embedding(2, c.embedding_size)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.Sequential(*[Block(c) for _ in range(c.layers)])
        self.ln_f = nn.LayerNorm(c.embedding_size)
        self.head = nn.Linear(c.embedding_size, c.vocab_size, bias=False)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(self, tokens, scaffold, targets=None):
        batch, length = tokens.size()
        if length > self.config.block_size:
            raise ValueError("Token sequence exceeds the configured block size")
        if scaffold.size(1) != self.config.scaffold_length:
            raise ValueError("Scaffold tensor has the wrong sequence length")
        token_type = self.type_emb(
            torch.ones((batch, length), dtype=torch.long, device=tokens.device)
        )
        token_state = self.tok_emb(tokens) + self.pos_emb[:, :length, :] + token_type
        scaffold_type = self.type_emb(
            torch.zeros((batch, 1), dtype=torch.long, device=tokens.device)
        )
        scaffold_state = self.tok_emb(scaffold) + scaffold_type
        state = self.drop(torch.cat([scaffold_state, token_state], dim=1))
        state = self.ln_f(self.blocks(state))
        logits = self.head(state[:, self.config.scaffold_length :, :])
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def configure_optimizer(self, learning_rate: float, weight_decay: float = 0.1):
        decay, no_decay = set(), set()
        whitelist = (nn.Linear,)
        blacklist = (nn.LayerNorm, nn.Embedding)
        for module_name, module in self.named_modules():
            for parameter_name, _ in module.named_parameters(recurse=False):
                full_name = f"{module_name}.{parameter_name}" if module_name else parameter_name
                if parameter_name.endswith("bias"):
                    no_decay.add(full_name)
                elif parameter_name.endswith("weight") and isinstance(module, whitelist):
                    decay.add(full_name)
                elif parameter_name.endswith("weight") and isinstance(module, blacklist):
                    no_decay.add(full_name)
        no_decay.add("pos_emb")
        parameters = dict(self.named_parameters())
        if decay | no_decay != set(parameters):
            missing = sorted(set(parameters) - (decay | no_decay))
            raise RuntimeError(f"Optimizer grouping missed parameters: {missing}")
        groups = [
            {"params": [parameters[name] for name in sorted(decay)], "weight_decay": weight_decay},
            {"params": [parameters[name] for name in sorted(no_decay)], "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.95))


@torch.no_grad()
def sample_tokens(
    model: ScaffoldConditionedGPT,
    prefix,
    scaffold,
    steps: int = 100,
    temperature: float = 1.0,
    top_k: int = 10,
):
    model.eval()
    tokens = prefix
    for _ in range(steps):
        conditioned = tokens[:, -model.config.block_size :]
        logits = model(conditioned, scaffold)[0][:, -1, :] / temperature
        if top_k:
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < values[:, [-1]]] = -float("inf")
        next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        tokens = torch.cat((tokens, next_token), dim=1)
    return tokens
