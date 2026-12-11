"""Minimal inference-only RetroStar planner assembly."""

from __future__ import annotations

import time

import pandas as pd
import torch
from rdkit import Chem

from .mlp_retrosyn.mlp_inference import MLPModel
from .retro_star.alg import molstar
from .retro_star.common.smiles_to_fp import smiles_to_fp
from .retro_star.model import ValueMLP
from .settings import SynthesisSettings


def canonical_smiles(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid target SMILES: {smiles}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


class RetroStarPlanner:
    def __init__(self, settings: SynthesisSettings):
        self.settings = settings
        self._starting_molecules = None
        self._one_step = None
        self._value_model = None
        self._device = None

    def _check_assets(self) -> None:
        for path in (
            self.settings.starting_molecules,
            self.settings.template_rules,
            self.settings.one_step_checkpoint,
            self.settings.value_checkpoint,
        ):
            if not path.is_file():
                raise FileNotFoundError(f"RetroStar asset not found: {path}")

    def _load_starting_molecules(self) -> None:
        if self._starting_molecules is not None:
            return
        self._check_assets()
        frame = pd.read_csv(self.settings.starting_molecules, usecols=["mol"])
        self._starting_molecules = set(frame["mol"].dropna().astype(str))

    def _resolve_device(self) -> torch.device:
        value = self.settings.device
        if value == "auto":
            value = "cuda:0" if torch.cuda.is_available() else "cpu"
        return torch.device(value)

    def _load_models(self) -> None:
        if self._one_step is not None:
            return
        self._device = self._resolve_device()
        self._one_step = MLPModel(
            str(self.settings.one_step_checkpoint),
            str(self.settings.template_rules),
            device=-1,
        )
        self._value_model = ValueMLP(
            n_layers=1,
            fp_dim=2048,
            latent_dim=128,
            dropout_rate=0.1,
            device=self._device,
        ).to(self._device)
        state = torch.load(self.settings.value_checkpoint, map_location=self._device)
        self._value_model.load_state_dict(state)
        self._value_model.eval()

    def _value(self, smiles: str) -> float:
        fingerprint = smiles_to_fp(smiles, fp_dim=2048).reshape(1, -1)
        tensor = torch.as_tensor(
            fingerprint, dtype=torch.float32, device=self._device
        )
        with torch.no_grad():
            return float(self._value_model(tensor).item())

    def plan(self, target_smiles: str) -> dict:
        target = canonical_smiles(target_smiles)
        self._load_starting_molecules()
        if target_smiles in self._starting_molecules or target in self._starting_molecules:
            return {
                "route_status": "terminal_starting_material",
                "target_smiles": target,
                "iterations": 0,
                "route": {
                    "target": target,
                    "steps": [],
                    "terminal_materials": [target],
                    "total_cost": 0.0,
                    "length": 0,
                    "optimal": True,
                },
                "route_steps": [],
                "terminal_materials": [target],
                "route_cost": 0.0,
                "route_length": 0,
                "elapsed_seconds": 0.0,
            }

        self._load_models()

        def expand(smiles):
            return self._one_step.run(smiles, topk=self.settings.expansion_topk)

        started = time.time()
        success, payload = molstar(
            target_mol=target,
            target_mol_id=0,
            starting_mols=self._starting_molecules,
            expand_fn=expand,
            value_fn=self._value,
            iterations=self.settings.iterations,
        )
        elapsed = time.time() - started
        route, iterations = payload
        if not success:
            return {
                "route_status": "not_found",
                "target_smiles": target,
                "iterations": iterations,
                "elapsed_seconds": elapsed,
            }
        serialized = route.to_dict()
        return {
            "route_status": "route_found",
            "target_smiles": target,
            "iterations": iterations,
            "route": serialized,
            "route_steps": serialized["steps"],
            "terminal_materials": serialized["terminal_materials"],
            "route_cost": float(route.total_cost),
            "route_length": int(route.length),
            "elapsed_seconds": elapsed,
        }
