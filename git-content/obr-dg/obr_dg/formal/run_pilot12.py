"""Twelve-epoch comparison using the official split, seed and evaluation pipeline."""

from obr_dg.formal.run_formal import run_experiments


if __name__ == "__main__":
    run_experiments(pilot=True)
