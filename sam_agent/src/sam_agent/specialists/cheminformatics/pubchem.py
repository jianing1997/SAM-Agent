"""Small PubChem PUG REST client used for identity and name conversion."""

from __future__ import annotations

from urllib.parse import quote

import requests


PROPERTIES = "CanonicalSMILES,IsomericSMILES,IUPACName,InChIKey,MolecularFormula"


class PubChemClient:
    base_url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

    def __init__(self, timeout: float = 20.0, session=None):
        self.timeout = timeout
        self.session = session or requests.Session()

    def _lookup(self, namespace: str, value: str) -> dict | None:
        encoded = quote(value, safe="")
        url = f"{self.base_url}/compound/{namespace}/{encoded}/property/{PROPERTIES}/JSON"
        response = self.session.get(url, timeout=self.timeout)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        records = response.json().get("PropertyTable", {}).get("Properties", [])
        if not records:
            return None
        record = records[0]
        return {
            "cid": record.get("CID"),
            "canonical_smiles": record.get("CanonicalSMILES")
            or record.get("ConnectivitySMILES"),
            "isomeric_smiles": record.get("IsomericSMILES")
            or record.get("SMILES"),
            "iupac_name": record.get("IUPACName"),
            "inchikey": record.get("InChIKey"),
            "molecular_formula": record.get("MolecularFormula"),
        }

    def lookup_name(self, name: str) -> dict | None:
        return self._lookup("name", name)

    def lookup_smiles(self, smiles: str) -> dict | None:
        return self._lookup("smiles", smiles)
