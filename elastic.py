#!/usr/bin/env python3
"""Preview or submit an elastic request from a source checkout."""

import sys

from rl import main as forward


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--no-elastic-execution" in args:
        raise ValueError("Remove --no-elastic-execution when using elastic.py")
    if "--elastic-execution" not in args:
        args.append("--elastic-execution")
    return forward(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2) from None
