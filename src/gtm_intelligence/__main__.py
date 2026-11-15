"""CLI. `gates` prints the not-run table and does not dial."""

from __future__ import annotations

import json
import sys

from gtm_intelligence.gates import report


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    command = args[0] if args else "gates"
    if command != "gates":
        print("usage: python -m gtm_intelligence gates")
        return 2
    print(json.dumps(report(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
