"""Sequential structural categories used for category-stratified sampling."""

from __future__ import annotations

from rdkit import Chem

CATEGORY_ORDER = (
    "chain",
    "naphthalimide",
    "triphenylamine",
    "carbazole",
    "bithiophene",
    "monocyclic",
    "others",
)

PATTERNS = {
    "naphthalimide": Chem.MolFromSmiles("O=C1NC(=O)C2=CC=CC3=C2C1=CC=C3"),
    "triphenylamine": Chem.MolFromSmiles(
        "C1=CC=C(C=C1)N(C1=CC=CC=C1)C1=CC=CC=C1"
    ),
    "carbazole": Chem.MolFromSmiles("N1C2=C(C=CC=C2)C2=C1C=CC=C2"),
    "bithiophene": Chem.MolFromSmiles("S1C=CC=C1C1=CC=CS1"),
}


def assign_structural_category(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    ring_count = molecule.GetRingInfo().NumRings()
    if ring_count == 0:
        return "chain"
    for name in ("naphthalimide", "triphenylamine", "carbazole", "bithiophene"):
        if molecule.HasSubstructMatch(PATTERNS[name]):
            return name
    if ring_count == 1:
        return "monocyclic"
    return "others"
