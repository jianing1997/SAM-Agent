"""SVG molecular and reaction-route rendering."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Draw, rdChemReactions


def _write_svg(svg, runtime_dir: Path, stem: str) -> dict:
    runtime_dir.mkdir(parents=True, exist_ok=True)
    path = runtime_dir / f"{stem}_{uuid.uuid4().hex}.svg"
    path.write_text(str(svg), encoding="utf-8")
    return {"svg_path": str(path)}


def _add_svg_title(svg: str, title: str) -> str:
    """Add a visible title while preserving RDKit's SVG structure."""
    match = re.search(r"<svg\b[^>]*>", svg)
    if not match:
        return svg
    label = (
        f'<text x="12" y="20" font-family="sans-serif" font-size="16" '
        f'font-weight="bold">{title}</text>'
    )
    return svg[: match.end()] + label + svg[match.end() :]


def _add_svg_labels(svg: str, labels: list[str]) -> str:
    """Add machine-verifiable visible labels at the top of each grid cell."""
    match = re.search(r"<svg\b[^>]*>", svg)
    if not match:
        return svg
    elements = []
    for index, label in enumerate(labels):
        column = index % 5
        row = index // 5
        x = 12 + 200 * column
        y = 20 + 200 * row
        elements.append(
            f'<text x="{x}" y="{y}" font-family="sans-serif" font-size="16" '
            f'font-weight="bold">{label}</text>'
        )
    return svg[: match.end()] + "".join(elements) + svg[match.end() :]


def render_molecules(
    smiles: list[str], labels: list[str] | None, runtime_dir: Path
) -> tuple[dict | None, list[dict]]:
    molecules = []
    legends = []
    records = []
    invalid = []
    for index, value in enumerate(smiles):
        molecule = Chem.MolFromSmiles(value)
        label = labels[index] if labels is not None else str(index + 1)
        if molecule is None:
            invalid.append({"smiles": value, "label": label, "reason": "invalid_smiles"})
            continue
        canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
        chiral_centers = [
            {"atom_index": atom_index, "cip": cip}
            for atom_index, cip in Chem.FindMolChiralCenters(
                molecule,
                includeUnassigned=True,
                useLegacyImplementation=False,
            )
        ]
        molecules.append(molecule)
        legends.append(label)
        records.append(
            {
                "smiles": value,
                "canonical_smiles": canonical,
                "label": label,
                "chiral_centers": chiral_centers,
            }
        )
    if not molecules:
        return None, invalid
    svg = Draw.MolsToGridImage(
        molecules, legends=legends, molsPerRow=min(5, len(molecules)), useSVG=True
    )
    svg = _add_svg_labels(str(svg), legends)
    artifact = _write_svg(svg, runtime_dir, "molecules")
    artifact["molecules"] = records
    return artifact, invalid


def _parse_route(route_data: str) -> list[tuple[str, str]]:
    steps = []
    for raw_step in route_data.split("|"):
        step = raw_step.strip()
        if not step:
            continue
        if ">>" in step:
            reactants, product = step.split(">>", 1)
        else:
            parts = step.split(">")
            if len(parts) < 3:
                raise ValueError(f"Invalid route step: {step}")
            product, reactants = parts[0].strip(), parts[-1].strip()
        if Chem.MolFromSmiles(product) is None:
            raise ValueError(f"Invalid product SMILES in route: {product}")
        if any(Chem.MolFromSmiles(item) is None for item in reactants.split(".")):
            raise ValueError(f"Invalid reactant SMILES in route: {reactants}")
        steps.append((reactants, product))
    if not steps:
        raise ValueError("No reaction steps found")
    return steps


def render_route(route_data: str, runtime_dir: Path) -> list[dict]:
    records = []
    for index, (reactants, product) in enumerate(_parse_route(route_data), start=1):
        reaction = rdChemReactions.ReactionFromSmarts(f"{reactants}>>{product}")
        if reaction is None:
            raise ValueError(f"Could not construct reaction step {index}")
        svg = Draw.ReactionToImage(reaction, subImgSize=(400, 200), useSVG=True)
        svg = _add_svg_title(str(svg), f"Step {index}")
        artifact = _write_svg(svg, runtime_dir, f"reaction_step_{index}")
        records.append(
            {
                "step": index,
                "reactants": reactants,
                "product": product,
                "step_label": f"Step {index}",
                **artifact,
            }
        )
    return records
