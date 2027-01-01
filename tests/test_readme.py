"""Run the README's pycon examples without treating closing fences as output."""

import doctest
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"


def _readme_sessions() -> list[doctest.DocTest]:
    """Extract each transcript with its own namespace and original line numbers."""
    parser = doctest.DocTestParser()
    sessions = []
    lines = enumerate(README.read_text(encoding="utf-8").splitlines(keepends=True), start=1)
    for opening, line in lines:
        if line.rstrip() != "```pycon":
            continue
        block = []
        for _, content in lines:
            if content.rstrip() == "```":
                break
            block.append(content)
        else:
            pytest.fail(f"README.md:{opening}: unclosed pycon fence")
        name = f"README.md:{opening + 1}"
        sessions.append(parser.get_doctest("".join(block), {}, name, str(README), opening))
    if len(sessions) < 2:
        pytest.fail("Expected both linear and nonlinear pycon examples in README.md")
    return sessions


@pytest.mark.parametrize("session", _readme_sessions(), ids=lambda session: session.name)
def test_readme(session: doctest.DocTest) -> None:
    """Check the documented output of every prompt in one transcript."""
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    result = runner.run(session)
    assert result.attempted > 0, f"No prompts ran in {session.name}"
    assert result.failed == 0
