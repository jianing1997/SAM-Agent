"""Generation specialist backed by the released SAM-GPT model."""

from __future__ import annotations

import json

import torch
from rdkit import Chem

from ...contracts import ToolResult
from .chemistry import (
    canonical_smiles,
    normalize_anchor,
    tokenize,
    validate_candidate,
)
from .model import ScaffoldConditionedGPT, sample_tokens
from .settings import GenerationSettings


class GenerationAgent:
    def __init__(self, settings: GenerationSettings | None = None):
        self.settings = settings or GenerationSettings.from_env()
        self._model = None
        self._vocabulary = None
        self._device = None

    def __call__(
        self,
        count: int,
        scaffold_smiles: list[str],
        anchoring_group_smiles: str,
    ) -> ToolResult:
        return self.generate(count, scaffold_smiles, anchoring_group_smiles)

    def _load(self):
        if self._model is not None:
            return
        if not self.settings.model_path.is_file():
            raise FileNotFoundError(f"SAM-GPT weights not found: {self.settings.model_path}")
        if not self.settings.vocabulary_path.is_file():
            raise FileNotFoundError(
                f"SAM-GPT vocabulary not found: {self.settings.vocabulary_path}"
            )
        vocabulary = json.loads(
            self.settings.vocabulary_path.read_text(encoding="utf-8")
        )
        if len(vocabulary) != ScaffoldConditionedGPT.vocab_size:
            raise ValueError("SAM-GPT vocabulary must contain exactly 117 tokens")
        device_name = self.settings.device
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_name)
        model = ScaffoldConditionedGPT()
        model.load_state_dict(torch.load(self.settings.model_path, map_location=device))
        model.to(device)
        model.eval()
        self._vocabulary = vocabulary
        self._device = device
        self._model = model

    def _sample_batch(self, anchor_tokens, scaffold_tokens, batch_size):
        prefix = torch.tensor(
            [self._vocabulary[token] for token in anchor_tokens],
            dtype=torch.long,
            device=self._device,
        )[None, :].repeat(batch_size, 1)
        padded_scaffold = scaffold_tokens + ["<"] * (
            ScaffoldConditionedGPT.scaffold_length - len(scaffold_tokens)
        )
        scaffold = torch.tensor(
            [self._vocabulary[token] for token in padded_scaffold],
            dtype=torch.long,
            device=self._device,
        )[None, :].repeat(batch_size, 1)
        sampled = sample_tokens(self._model, prefix, scaffold)
        inverse_vocabulary = {index: token for token, index in self._vocabulary.items()}
        return [
            "".join(inverse_vocabulary[int(index)] for index in row).replace("<", "")
            for row in sampled
        ]

    def generate(
        self,
        count: int,
        scaffold_smiles: list[str],
        anchoring_group_smiles: str,
    ) -> ToolResult:
        capability = "generate"
        try:
            self._load()
            scaffolds = list(
                dict.fromkeys(canonical_smiles(item) for item in scaffold_smiles)
            )
            if not scaffolds:
                raise ValueError("At least one scaffold SMILES is required")
            anchor_condition = normalize_anchor(anchoring_group_smiles)
            anchor_tokens = tokenize(anchor_condition, self._vocabulary, 99)
            prepared_scaffolds = [
                (
                    value,
                    Chem.MolFromSmiles(value),
                    tokenize(
                        value,
                        self._vocabulary,
                        ScaffoldConditionedGPT.scaffold_length,
                    ),
                )
                for value in scaffolds
            ]
            anchor_molecule = Chem.MolFromSmiles(anchor_condition)
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            return ToolResult(
                entity="generation_agent",
                capability=capability,
                status="unavailable",
                evidence_type="tool_prediction",
                message=str(exc),
            )
        except (TypeError, ValueError) as exc:
            return ToolResult(
                entity="generation_agent",
                capability=capability,
                status="error",
                evidence_type="tool_prediction",
                message=str(exc),
            )

        batch_size = min(max(count, 8), 100)
        max_samples = min(10000, max(count * 12, batch_size * len(scaffolds) * 3))
        accepted = {}
        sampled_count = 0
        stagnant_rounds = 0
        while (
            len(accepted) < count
            and sampled_count < max_samples
            and stagnant_rounds < 12
        ):
            added_this_round = 0
            for scaffold_value, scaffold_molecule, scaffold_tokens in prepared_scaffolds:
                current_batch = min(batch_size, max_samples - sampled_count)
                if current_batch <= 0:
                    break
                try:
                    candidates = self._sample_batch(
                        anchor_tokens, scaffold_tokens, current_batch
                    )
                except (RuntimeError, OSError) as exc:
                    return ToolResult(
                        entity="generation_agent",
                        capability=capability,
                        status="unavailable",
                        evidence_type="tool_prediction",
                        message=str(exc),
                    )
                sampled_count += current_batch
                for candidate in candidates:
                    canonical = validate_candidate(
                        candidate, scaffold_molecule, anchor_molecule
                    )
                    if canonical is None or canonical in accepted:
                        continue
                    accepted[canonical] = {
                        "smiles": canonical,
                        "scaffold_condition": scaffold_value,
                        "anchoring_group": anchor_condition,
                        "generation_method": "sam_gpt",
                        "synthesizability_validated": False,
                    }
                    added_this_round += 1
                    if len(accepted) >= count:
                        break
                if len(accepted) >= count:
                    break
            stagnant_rounds = 0 if added_this_round else stagnant_rounds + 1

        records = list(accepted.values())[:count]
        status = "complete" if len(records) == count else "partial"
        return ToolResult(
            entity="generation_agent",
            capability=capability,
            status=status,
            evidence_type="tool_prediction",
            records=records,
            message=(
                None
                if status == "complete"
                else f"SAM-GPT generated {len(records)} of {count} requested molecules."
            ),
            metadata={
                "requested_count": count,
                "generated_count": len(records),
                "sampled_count": sampled_count,
                "stop_reason": (
                    "target_reached"
                    if len(records) == count
                    else "sampling_limit_reached"
                ),
            },
        )
