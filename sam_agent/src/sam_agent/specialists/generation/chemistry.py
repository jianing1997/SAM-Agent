"""Input normalization and minimal chemical validity checks for SAM-GPT output."""

from __future__ import annotations

import re

from rdkit import Chem


TOKEN_PATTERN = re.compile(
    r"(\[[^\]]+]|<|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)


def tokenize(smiles: str, vocabulary: dict[str, int], max_length: int) -> list[str]:
    tokens = TOKEN_PATTERN.findall(smiles)
    if not tokens or "".join(tokens) != smiles:
        raise ValueError(f"Unsupported SMILES tokens: {smiles}")
    unknown = [token for token in tokens if token not in vocabulary]
    if unknown:
        raise ValueError(f"Tokens are absent from the SAM-GPT vocabulary: {unknown}")
    if len(tokens) > max_length:
        raise ValueError(f"SMILES exceeds the SAM-GPT token limit of {max_length}")
    return tokens


def canonical_smiles(value: str) -> str:
    molecule = Chem.MolFromSmiles(value or "")
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {value}")
    return Chem.MolToSmiles(molecule, canonical=True)


def _anchor_kind(anchor):
    atomic_numbers = {atom.GetAtomicNum() for atom in anchor.GetAtoms()}
    if 15 in atomic_numbers:
        return "phosphonic_acid"
    if 16 in atomic_numbers and sum(
        atom.GetAtomicNum() == 8 for atom in anchor.GetAtoms()
    ) >= 3:
        return "sulfonic_acid"
    for atom in anchor.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        oxygen_bonds = [
            bond
            for bond in atom.GetBonds()
            if bond.GetOtherAtom(atom).GetAtomicNum() == 8
        ]
        if any(
            bond.GetBondType() == Chem.BondType.DOUBLE for bond in oxygen_bonds
        ) and any(bond.GetBondType() == Chem.BondType.SINGLE for bond in oxygen_bonds):
            return "carboxylic_acid"
    return None


def normalize_anchor(anchor_smiles: str) -> str:
    anchor = Chem.MolFromSmiles(anchor_smiles or "")
    if anchor is None:
        raise ValueError("Invalid anchoring-group SMILES")
    native_conditions = {
        "phosphonic_acid": "O=P(O)(O)",
        "sulfonic_acid": "O=S(=O)(O)",
        "carboxylic_acid": "O=C(O)",
    }
    return native_conditions.get(_anchor_kind(anchor), anchor_smiles)


def _has_acid_anchor(molecule, atomic_number, double_oxygens, hydroxyls):
    for center in molecule.GetAtoms():
        if center.GetAtomicNum() != atomic_number:
            continue
        observed_double_oxygens = 0
        observed_hydroxyls = 0
        direct_carbons = 0
        for bond in center.GetBonds():
            neighbour = bond.GetOtherAtom(center)
            if neighbour.GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE:
                observed_double_oxygens += 1
            elif (
                neighbour.GetAtomicNum() == 8
                and bond.GetBondType() == Chem.BondType.SINGLE
                and neighbour.GetDegree() == 1
                and neighbour.GetFormalCharge() == 0
                and neighbour.GetTotalNumHs() == 1
            ):
                observed_hydroxyls += 1
            elif neighbour.GetAtomicNum() == 6:
                direct_carbons += 1
        if (
            observed_double_oxygens == double_oxygens
            and observed_hydroxyls == hydroxyls
            and direct_carbons >= 1
        ):
            return True
    return False


def _matches_anchor(molecule, anchor):
    kind = _anchor_kind(anchor)
    if kind == "phosphonic_acid":
        return _has_acid_anchor(molecule, 15, 1, 2)
    if kind == "sulfonic_acid":
        return _has_acid_anchor(molecule, 16, 2, 1)
    if kind == "carboxylic_acid":
        return _has_acid_anchor(molecule, 6, 1, 1)
    return molecule.HasSubstructMatch(anchor)


def validate_candidate(smiles: str, scaffold, anchor) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        return None
    if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
        return None
    if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
        return None
    if not molecule.HasSubstructMatch(scaffold) or not _matches_anchor(molecule, anchor):
        return None
    return Chem.MolToSmiles(molecule, canonical=True)
