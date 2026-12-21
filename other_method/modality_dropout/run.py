import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _run_integrated import run_integrated


if __name__ == "__main__":
    run_integrated("modality_dropout")
