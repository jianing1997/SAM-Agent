"""MolPort exact-structure supplier-record lookup."""

from __future__ import annotations

import requests

from .standardization import canonical_smiles


class MolPortClient:
    endpoint = "https://api.molport.com/api/chemical-search/search"

    def __init__(self, api_key: str, timeout: float = 20.0, session=None):
        self.api_key = api_key
        self.timeout = timeout
        self.session = session or requests.Session()

    def lookup(self, smiles: str) -> list[dict]:
        normalized = canonical_smiles(smiles)
        response = self.session.post(
            self.endpoint,
            json={
                "API Key": self.api_key,
                "Structure": normalized,
                "Search Type": 5,
                "Maximum Search Time": 15000,
                "Maximum Result Count": 100,
                "Chemical Similarity Index": 0.9,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        molecules = (response.json().get("Data") or {}).get("Molecules") or []
        return [
            {
                "input_smiles": smiles,
                "canonical_smiles": normalized,
                "molport_id": molecule["Id"],
                "supplier_url": (
                    "https://www.molport.com/shop/molecule-link/load-molecule/"
                    f"{molecule['Id']}"
                ),
                "availability": "listing_found",
            }
            for molecule in molecules
            if molecule.get("Id") is not None
        ]
