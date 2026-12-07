"""Compatibility entry point for the offline native Duel episode audit."""

from runpy import run_module

if __name__ == "__main__":
    run_module("nemotron_duel_rl.audit_live", run_name="__main__")
