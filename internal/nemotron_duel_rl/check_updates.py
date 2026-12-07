"""Compatibility entry point for the Nemotron GPU qualification script."""

from runpy import run_module

if __name__ == "__main__":
    run_module("nemotron_duel_rl.check_updates", run_name="__main__")
