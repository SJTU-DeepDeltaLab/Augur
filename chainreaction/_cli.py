"""Tiny sub-command dispatcher shared by `python -m chainreaction.render` and `python -m chainreaction.assemble`."""
from __future__ import annotations

import importlib
import sys


def dispatch(prog: str, commands: dict, argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in commands:
        print(f"usage: python -m {prog} <command> [options]\n\ncommands:")
        for name, (mod, desc) in commands.items():
            print(f"  {name:<22} {desc}  ({mod})")
        print(f"\nRun 'python -m {prog} <command> --help' for the options of one command.")
        return 0 if argv and argv[0] in ("-h", "--help") else (2 if argv else 0)
    mod, _ = commands[argv[0]]
    sys.argv = [f"{prog} {argv[0]}"] + argv[1:]
    rc = importlib.import_module(mod).main()
    return int(rc or 0)
