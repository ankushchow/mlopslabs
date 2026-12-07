# MLOps Lab 6 — ML Metadata lineage

This submission adapts [Ramin Mohammadi's MLMD Lab 1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/MLMD_Labs/Lab1). It retains the **register types → record input → run a process → record outputs → query lineage** workflow using the actual `ml-metadata` library. This is Lab 6 in this repository; the source tutorial is MLMD Lab 1. Everything runs independently of earlier labs.

## Changes from the starter

| Area | Starter | This lab |
|---|---|---|
| Data | Downloaded Chicago Taxi CSV | Bundled synthetic greenhouse readings; no runtime download |
| Processing | TensorFlow Data Validation infers a protobuf schema | Python CSV profiling produces a JSON row schema and column statistics |
| Storage | Temporary in-memory metadata store | Persistent local SQLite metadata store |
| Artifacts | Records dataset and schema; defines a statistics type | Records dataset snapshot, schema, and statistics with SHA-256 checksums |
| Execution | Custom string state | MLMD's built-in `RUNNING`, `COMPLETE`, and `FAILED` states |
| Context | One demo context with schema attribution | Named run context containing the execution and all three artifacts |
| Queries | Notebook inspects events by list position | Commands select input/output event types and trace either output to its source |
| Verification | Interactive notebook walkthrough | Automated tests, separate-process persistence checks, and GitHub Actions |

## Concepts

- **Artifact:** a recorded file, such as `input.csv` or `schema.json`. Its type defines its metadata properties.
- **Execution:** one CSV profiling attempt, including its current state and any error.
- **Event:** links an artifact to an execution as an input or output.
- **Context:** groups one named run. Attributions connect artifacts to it; associations connect executions to it.

```text
Run context: greenhouse-v1
  Dataset snapshot ──INPUT──> CSVProfiling execution ──OUTPUT──> Schema
                                                   └─OUTPUT──> Statistics
```

The SQLite database stores metadata and relationships. The CSV and JSON files live separately on disk. The key investigation is: **Which input produced this schema, and which execution created it?**

## Dataset and profiling

`data/greenhouse.csv` contains **24 synthetic readings**, created for this exercise: eight each for the north, south, and east zones. Columns are `zone`, `temperature_c`, `humidity_pct`, and `light_lux`. These are illustrative values, not measurements from a real facility; there is no prediction target or trained model.

Each run saves its own input snapshot before processing. Numeric columns receive minimum, maximum, and mean statistics; categorical columns receive value counts. Whole-valued numeric columns infer `integer`, other numeric columns infer `number`, and mixed/text columns infer `string`. The JSON schema describes a parsed row with those types, required fields, and no extra fields. It is not a TFDV schema and does not itself convert CSV strings into numbers.

Empty datasets, duplicate/blank headers, missing/extra cells, and nonfinite numbers are rejected. This is a small in-memory profiler; inferred types describe the observed sample and do not establish domain rules or detect data drift.

## Setup

Use **Python 3.11** (validated locally with 3.11.14). The selected MLMD 1.21.0 wheels support Apple Silicon macOS and Linux x86-64 with glibc 2.39 or newer, such as Ubuntu 24.04. Native Windows and Intel macOS are outside this lab's setup. Internet access is needed to install packages; subsequent runs use bundled data.

From the repository root:

```sh
cd lab6
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

In PyCharm, select `lab6/.venv` as the interpreter and `lab6` as the working directory. Run all commands below from `lab6` with that environment activated.

## Run and inspect lineage

```sh
python -m pytest -q
python -m src run --run-id greenhouse-v1
python -m src query --run-id greenhouse-v1
```

Success prints `"state": "COMPLETE"`, one `Dataset` input, and `Schema` and `Statistics` outputs. The query command starts a new Python process and retrieves the saved metadata. It also verifies the recorded file checksums.

Copy the `id` of the **Schema** entry under `outputs` and replace `SCHEMA_ID` below:

```sh
python -m src trace --artifact-id SCHEMA_ID
```

The result identifies the schema, its producing execution, and the input dataset snapshot. This query follows MLMD events, not filenames or assumed ID ordering. It also works with the Statistics artifact ID.

Outputs are saved under:

```text
artifacts/
  metadata.sqlite
  greenhouse-v1/
    input.csv
    schema.json
    statistics.json
```

Run again with a fresh name, such as `--run-id greenhouse-v2`, to keep separate history in the same database. Use `--data path/to/readings.csv` for another CSV. Reusing a run name is rejected; earlier files and records remain intact. `--root path/to/output` changes the storage directory for all three commands.

## Demonstrate a failed execution

Create an intentionally invalid input and run it:

```sh
python -c 'from pathlib import Path; Path("artifacts/invalid.csv").write_text("zone,temperature_c\nnorth,NaN\n")'
python -m src run --run-id invalid-readings --data artifacts/invalid.csv
```

The run command exits with code **1** because `NaN` is not finite. Inspect the recorded failure:

```sh
python -m src query --run-id invalid-readings
```

It reports `FAILED`, the input snapshot, an error message, and no output artifacts for this validation failure. Use a new run name after correcting input. Errors detected before execution starts, such as a missing input file or invalid run name, do not create an execution.

## Verification and GitHub Actions

Local validation passed **18 tests** and `pip check`. Tests cover calculated statistics, invalid CSVs, real MLMD records and context membership, two runs with different input versions, reverse lineage, persisted failure state, duplicate protection, checksum tampering, and CLI queries in separate processes.

The repository's `.github/workflows/lab6.yml` installs requirements on Ubuntu 24.04 with Python 3.11.14, runs tests, records a demo run, and checks that a separate query returns the same report. It uploads the test report and generated artifacts for 30 days. Hosted Actions execution remains unverified until a pushed run completes.

Generated files and environments are ignored by Git. Artifact URIs are absolute local paths: keep the database and files at their recorded location for checksum-verified queries. Downloaded CI artifacts can be inspected as files; rerun the demo locally to create local URIs. This exercise assumes one writer and does not provide transactions across both the filesystem and database.
