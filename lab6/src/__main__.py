"""Run from lab6: python -m src {run,query,trace}."""

import argparse
import csv
import json
from pathlib import Path

from .lineage import query_run, run_profile, trace_artifact


def main():
    parser = argparse.ArgumentParser(description="MLMD CSV profiling and lineage")
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run", help="Profile a CSV and record its lineage")
    run.add_argument("--data", type=Path, default=Path("data/greenhouse.csv"))
    for name, command in (("run", run), ("query", subcommands.add_parser("query")),
                          ("trace", subcommands.add_parser("trace"))):
        command.add_argument("--root", type=Path, default=Path("artifacts"))
        if name == "trace":
            command.add_argument("--artifact-id", type=int, required=True)
        else:
            command.add_argument("--run-id", required=True)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run_profile(args.data, args.root, args.run_id)
        elif args.command == "query":
            report = query_run(args.root, args.run_id)
        else:
            report = trace_artifact(args.root, args.artifact_id)
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
