"""Export ensemble atom-level Grad-CAM attention for the HOMO predictor."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from rdkit import Chem

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))


def normalize(values):
    values = torch.relu(values)
    minimum, maximum = values.min(), values.max()
    if float(maximum - minimum) > 0:
        values = (values - minimum) / (maximum - minimum)
    else:
        values = torch.zeros_like(values)
    return values.detach().cpu().numpy()


def raw_gradcam(model, inputs, target, layer_name):
    features, gradients = None, None

    def forward_hook(module, hook_inputs, output):
        del module, hook_inputs
        nonlocal features, gradients
        features = output
        output.register_hook(lambda grad: _store_gradient(grad))

    def _store_gradient(grad):
        nonlocal gradients
        gradients = grad

    layer = model.get_submodule(layer_name)
    handle = layer.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        prediction = model(**inputs)
        torch.nn.functional.mse_loss(prediction, target).backward()
        if features is None or gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture features and gradients")
        atom_features = features[0, 1:-1, :]
        atom_gradients = gradients[0, 1:-1, :]
        weights = atom_gradients.mean(dim=0)
        return (atom_features * weights).sum(dim=1).detach()
    finally:
        handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecules", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--backbone-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-column", default="reference_HOMO(eV)")
    parser.add_argument("--layer", default="encoder.layers.7.self_attn_layer_norm")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    os.environ["UNIMOL_WEIGHT_DIR"] = str(args.backbone_dir.resolve())

    from unimol_tools.data.conformer import ConformerGen
    from unimol_tools.models.unimol import UniMolModel

    config = yaml.safe_load((args.model_dir / "config.yaml").read_text(encoding="utf-8"))
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    scaler = joblib.load(args.model_dir / "target_scaler.ss")
    table = pd.read_csv(args.molecules)
    required = {"molecule_id", "SMILES", args.target_column}
    if not required.issubset(table.columns):
        raise ValueError(f"Molecule table requires columns: {sorted(required)}")

    conformer = ConformerGen(**config)
    model = UniMolModel(
        output_dim=1,
        data_type=config.get("data_type", "molecule"),
        remove_hs=config.get("remove_hs", True),
        pooler_dropout=0,
    ).to(device)
    rows = []
    for _, record in table.iterrows():
        smiles = record["SMILES"]
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid SMILES for molecule_id={record['molecule_id']}")
        if config.get("remove_hs", True):
            molecule = Chem.RemoveHs(Chem.AddHs(molecule))
        else:
            molecule = Chem.AddHs(molecule)
        atoms = [atom.GetSymbol() for atom in molecule.GetAtoms()]
        feature = conformer.transform([smiles])[0]
        inputs, _ = model.batch_collate_fn([(feature, 0.0)])
        inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
        reference = np.array([[record[args.target_column]]], dtype=float)
        scaled_target = scaler.transform(reference) if scaler is not None else reference
        target = torch.tensor(scaled_target, dtype=torch.float32, device=device)
        fold_cams = []
        for fold in range(5):
            model.load_pretrained_weights(args.model_dir / f"model_{fold}.pth", strict=True)
            model.eval()
            fold_cams.append(raw_gradcam(model, inputs, target, args.layer).cpu())
        ensemble = normalize(torch.stack(fold_cams).mean(dim=0))
        if len(ensemble) != len(atoms):
            raise RuntimeError(
                f"Atom/attention length mismatch for molecule_id={record['molecule_id']}: "
                f"{len(atoms)} atoms versus {len(ensemble)} scores"
            )
        rows.extend(
            {
                "molecule_id": record["molecule_id"],
                "atom_index": index,
                "element": element,
                "attention_score": float(score),
            }
            for index, (element, score) in enumerate(zip(atoms, ensemble))
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
