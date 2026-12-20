import pytest

from agentic_rag.agent.tools import ToolError, calculate


def test_calculator_basic_arithmetic() -> None:
    assert calculate("2 + 3 * 4") == "14"
    assert calculate("(2 + 3) * 4") == "20"
    assert calculate("8 / 2") == "4"


def test_calculator_rejects_python() -> None:
    with pytest.raises(ToolError):
        calculate("__import__('os').system('echo hi')")
    with pytest.raises(ToolError):
        calculate("1 / 0")
