"""Tool safety and correctness: calculator whitelist, sandbox fencing, fetch stub."""

from __future__ import annotations

import pytest

from veriloop.tools import calculator, default_registry, make_file_read, make_web_fetch


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("17 * 23", "391"),
        ("(2 + 3) * 4", "20"),
        ("7 / 2", "3.5"),
        ("2 ** 10", "1024"),
        ("-5 + 3", "-2"),
        ("10 % 3", "1"),
    ],
)
def test_calculator_correctness(expression, expected):
    assert calculator(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('true')",
        "open('/etc/passwd')",
        "a + 1",
        "(1).__class__",
        "9 ** 999",  # exponent cap
        "1;2",
    ],
)
def test_calculator_rejects_unsafe_expressions(expression):
    with pytest.raises(ValueError):
        calculator(expression)


def test_file_read_within_sandbox(tmp_path):
    sandbox = tmp_path / "box"
    sandbox.mkdir()
    (sandbox / "notes.txt").write_text("hello sandbox\n")
    tool = make_file_read(sandbox)
    assert tool.run({"path": "notes.txt"}) == "hello sandbox\n"


def test_file_read_blocks_sandbox_escape(tmp_path):
    sandbox = tmp_path / "box"
    sandbox.mkdir()
    (tmp_path / "secret.txt").write_text("outside\n")
    tool = make_file_read(sandbox)
    with pytest.raises(PermissionError):
        tool.run({"path": "../secret.txt"})


def test_file_read_missing_file(tmp_path):
    tool = make_file_read(tmp_path)
    with pytest.raises(FileNotFoundError):
        tool.run({"path": "nope.txt"})


def test_web_fetch_offline_stub():
    tool = make_web_fetch(offline=True)
    out = tool.run({"url": "https://example.com"})
    assert "https://example.com" in out
    assert "stub" in out


def test_web_fetch_rejects_non_http():
    tool = make_web_fetch(offline=True)
    with pytest.raises(ValueError):
        tool.run({"url": "ftp://example.com/file"})


def test_default_registry_has_three_tools(tmp_path):
    registry = default_registry(tmp_path)
    assert len(registry) == 3
    assert {t.name for t in registry} == {"calculator", "file_read", "web_fetch"}
