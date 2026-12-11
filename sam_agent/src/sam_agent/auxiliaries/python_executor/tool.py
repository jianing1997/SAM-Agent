"""Stateful Python execution auxiliary used by the central coordinator."""

from __future__ import annotations

import ast
import contextlib
import io

from ...contracts import ToolResult


class PythonExecutor:
    def __init__(self, namespace: dict | None = None):
        self.namespace = {"__builtins__": __builtins__}
        if namespace:
            self.namespace.update(namespace)

    def __call__(self, command: str) -> ToolResult:
        capability = "execute"
        output = io.StringIO()
        try:
            tree = ast.parse(command, mode="exec")
            final_expression = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                final_expression = ast.Expression(tree.body.pop().value)
            with contextlib.redirect_stdout(output):
                if tree.body:
                    exec(compile(tree, "<sam-agent-python>", "exec"), self.namespace)
                value = (
                    eval(
                        compile(final_expression, "<sam-agent-python>", "eval"),
                        self.namespace,
                    )
                    if final_expression is not None
                    else None
                )
        except Exception as exc:
            return ToolResult(
                entity="python_executor",
                capability=capability,
                status="error",
                evidence_type="computed_result",
                message=f"{type(exc).__name__}: {exc}",
            )
        stdout = output.getvalue()
        records = [{"stdout": stdout, "result": repr(value) if value is not None else None}]
        return ToolResult(
            entity="python_executor",
            capability=capability,
            status="complete",
            evidence_type="computed_result",
            records=records,
        )
