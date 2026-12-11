"""Synthesis specialist backed by project-owned RetroStar inference code."""

from __future__ import annotations

from ...contracts import ToolResult
from .planner import RetroStarPlanner
from .settings import SynthesisSettings


class SynthesisAgent:
    def __init__(
        self,
        settings: SynthesisSettings | None = None,
        *,
        planner=None,
        planner_factory=RetroStarPlanner,
    ):
        self.settings = settings or SynthesisSettings.from_env()
        self._planner = planner
        self._planner_factory = planner_factory

    def __call__(self, target_smiles: str) -> ToolResult:
        capability = "plan_retrosynthesis"
        try:
            if self._planner is None:
                try:
                    self._planner = self._planner_factory(self.settings)
                    result = self._planner.plan(target_smiles)
                except RuntimeError as exc:
                    if self.settings.device == "cpu" or "cuda" not in str(exc).lower():
                        raise
                    self._planner = self._planner_factory(
                        self.settings.with_device("cpu")
                    )
                    result = self._planner.plan(target_smiles)
            else:
                result = self._planner.plan(target_smiles)
        except (FileNotFoundError, ModuleNotFoundError, OSError, RuntimeError) as exc:
            return ToolResult(
                entity="synthesis_agent",
                capability=capability,
                status="unavailable",
                evidence_type="tool_prediction",
                message=str(exc),
            )
        except (TypeError, ValueError) as exc:
            return ToolResult(
                entity="synthesis_agent",
                capability=capability,
                status="error",
                evidence_type="tool_prediction",
                message=str(exc),
            )

        route_status = result["route_status"]
        status = "complete" if route_status != "not_found" else "partial"
        return ToolResult(
            entity="synthesis_agent",
            capability=capability,
            status=status,
            evidence_type="tool_prediction",
            records=[result],
            message=(
                "RetroStar did not find a route within the configured search budget."
                if route_status == "not_found"
                else None
            ),
            metadata={
                "configured_iterations": self.settings.iterations,
                "expansion_topk": self.settings.expansion_topk,
            },
        )
