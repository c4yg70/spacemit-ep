"""Keep direct CLI imports available when running the CI runner's own tests."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
