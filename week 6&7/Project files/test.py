"""Run the offline Career & Interview Coach tests without calling an LLM."""

from pathlib import Path

import pytest


if __name__ == "__main__":
    tests = Path(__file__).resolve().parent / "tests" / "test_coach.py"
    raise SystemExit(pytest.main(["-q", str(tests)]))
