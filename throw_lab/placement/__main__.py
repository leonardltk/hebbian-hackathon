"""Run one independent simulation. No physical or network robot option."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from .adviser import AstraAdviser
from .decisions import Correction
from .simulation import CASES, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["simulate"])
    parser.add_argument("--case", choices=CASES, default="nominal")
    parser.add_argument(
        "--output", type=Path, required=True, help="New local run directory"
    )
    parser.add_argument("--adviser", choices=["offline", "astra"], default="offline")
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument(
        "--memory", type=Path, help="Reviewed next.json from the same calibrated rig"
    )
    args = parser.parse_args()
    if args.adviser == "astra" and not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY to use Astra. No simulation started.")
    adviser = AstraAdviser(args.model) if args.adviser == "astra" else None
    memory = Correction(**json.loads(args.memory.read_text())) if args.memory else None
    result = asyncio.run(simulate(args.output, args.case, adviser, memory))
    print(json.dumps(result, indent=2))
    return (
        0
        if result["result"]["outcome"] == "placed" and result["evaluation"]["contained"]
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
