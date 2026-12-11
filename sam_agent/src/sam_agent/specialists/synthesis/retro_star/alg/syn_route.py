import numpy as np
from queue import Queue

class SynRoute:
    def __init__(self, target_mol, succ_value, search_status):
        self.target_mol = target_mol
        self.mols = [target_mol]
        self.values = [None]
        self.templates = [None]
        self.parents = [-1]
        self.children = [None]
        self.optimal = False
        self.costs = {}

        self.succ_value = succ_value
        self.total_cost = 0
        self.length = 0
        self.search_status = search_status
        if self.succ_value <= self.search_status:
            self.optimal = True

    def _add_mol(self, mol, parent_id):
        self.mols.append(mol)
        self.values.append(None)
        self.templates.append(None)
        self.parents.append(parent_id)
        self.children.append(None)

        self.children[parent_id].append(len(self.mols)-1)

    def set_value(self, mol, value):
        assert mol in self.mols

        mol_id = self.mols.index(mol)
        self.values[mol_id] = value

    def add_reaction(self, mol, value, template, reactants, cost):
        assert mol in self.mols

        self.total_cost += cost
        self.length += 1

        parent_id = self.mols.index(mol)
        self.values[parent_id] = value
        self.templates[parent_id] = template
        self.children[parent_id] = []
        self.costs[parent_id] = cost

        for reactant in reactants:
            self._add_mol(reactant, parent_id)

    def to_dict(self):
        steps = []
        for product_id, template in enumerate(self.templates):
            child_ids = self.children[product_id]
            if template is None or child_ids is None:
                continue
            steps.append(
                {
                    "step": len(steps) + 1,
                    "product": self.mols[product_id],
                    "precursors": [self.mols[index] for index in child_ids],
                    "template": template,
                    "cost": float(self.costs[product_id]),
                }
            )
        terminal_materials = [
            mol
            for index, mol in enumerate(self.mols)
            if self.children[index] is None
        ]
        return {
            "target": self.target_mol,
            "steps": steps,
            "terminal_materials": terminal_materials,
            "total_cost": float(self.total_cost),
            "length": int(self.length),
            "optimal": bool(self.optimal),
        }
