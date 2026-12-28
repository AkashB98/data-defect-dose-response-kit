#!/usr/bin/env python3
"""Demo: run the full dose-response experiment and print the table."""
import sys

from cli import cmd_eval

if __name__ == "__main__":
    raise SystemExit(cmd_eval(write=False))
