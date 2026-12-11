"""Device specialist backed by the released 100-model SVM ensemble."""

from __future__ import annotations

import pickle
import warnings

import numpy as np

from ...contracts import ToolResult
from .features import build_features
from .settings import DeviceSettings


EFFICIENCY_CLASSES = {0: "low", 1: "medium", 2: "high"}


class DeviceAgent:
    def __init__(
        self,
        settings: DeviceSettings | None = None,
        *,
        models=None,
        scalers=None,
    ):
        self.settings = settings or DeviceSettings.from_env()
        self._models = models
        self._scalers = scalers

    def __call__(
        self,
        smiles: list[str],
        Cs_ratio: float,
        FA_ratio: float,
        Br_ratio: float,
        PVK_Eg: float,
        substrate: str,
    ) -> ToolResult:
        return self.predict(
            smiles,
            Cs_ratio=Cs_ratio,
            FA_ratio=FA_ratio,
            Br_ratio=Br_ratio,
            PVK_Eg=PVK_Eg,
            substrate=substrate,
        )

    def _load(self) -> None:
        if self._models is not None and self._scalers is not None:
            return
        if not self.settings.model_path.is_file():
            raise FileNotFoundError(
                f"Device model asset not found: {self.settings.model_path}"
            )
        if not self.settings.scaler_path.is_file():
            raise FileNotFoundError(
                f"Device scaler asset not found: {self.settings.scaler_path}"
            )
        with self.settings.model_path.open("rb") as handle:
            self._models = pickle.load(handle)
        with self.settings.scaler_path.open("rb") as handle:
            self._scalers = pickle.load(handle)
        if len(self._models) != 100:
            raise ValueError("Device model asset must contain exactly 100 classifiers")

    def predict(
        self,
        smiles: list[str],
        *,
        Cs_ratio: float,
        FA_ratio: float,
        Br_ratio: float,
        PVK_Eg: float,
        substrate: str,
    ) -> ToolResult:
        capability = "predict_efficiency_class"
        try:
            self._load()
        except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
            return ToolResult(
                entity="device_agent",
                capability=capability,
                status="unavailable",
                evidence_type="tool_prediction",
                message=str(exc),
            )
        except (TypeError, ValueError, pickle.UnpicklingError) as exc:
            return ToolResult(
                entity="device_agent",
                capability=capability,
                status="error",
                evidence_type="tool_prediction",
                message=str(exc),
            )

        records = []
        invalid_records = []
        for value in smiles:
            try:
                features = build_features(
                    value,
                    Cs_ratio=Cs_ratio,
                    FA_ratio=FA_ratio,
                    Br_ratio=Br_ratio,
                    PVK_Eg=PVK_Eg,
                    substrate=substrate,
                    scalers=self._scalers,
                )
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        message="X does not have valid feature names",
                        category=UserWarning,
                    )
                    predictions = np.asarray(
                        [int(model.predict(features)[0]) for model in self._models]
                    )
                mean_prediction = float(predictions.mean())
                label = 0 if mean_prediction < 0.5 else 1 if mean_prediction < 1.5 else 2
                records.append(
                    {
                        "smiles": value,
                        "efficiency_class": EFFICIENCY_CLASSES[label],
                        "efficiency_label": label,
                        "ensemble_size": len(self._models),
                    }
                )
            except (TypeError, ValueError) as exc:
                invalid_records.append({"smiles": value, "reason": str(exc)})
            except Exception as exc:
                return ToolResult(
                    entity="device_agent",
                    capability=capability,
                    status="error",
                    evidence_type="tool_prediction",
                    records=records,
                    invalid_records=invalid_records,
                    message=str(exc),
                )

        status = "complete" if not invalid_records else "partial"
        return ToolResult(
            entity="device_agent",
            capability=capability,
            status=status,
            evidence_type="tool_prediction",
            records=records,
            invalid_records=invalid_records,
            message=(
                None
                if status == "complete"
                else f"Predicted {len(records)} of {len(smiles)} molecules."
            ),
            metadata={
                "Cs_ratio": Cs_ratio,
                "FA_ratio": FA_ratio,
                "Br_ratio": Br_ratio,
                "PVK_Eg": PVK_Eg,
                "substrate": substrate,
            },
        )
