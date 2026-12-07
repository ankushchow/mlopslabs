import json
import subprocess
import sys
from pathlib import Path

import pytest
from ml_metadata.proto import metadata_store_pb2 as pb

from src.lineage import open_store, query_run, run_profile, trace_artifact
from src.profile import profile_csv


DATA = Path(__file__).resolve().parents[1] / "data" / "greenhouse.csv"


def test_schema_and_statistics(tmp_path):
    data = tmp_path / "sample.csv"
    data.write_text("zone,temperature,count\nnorth,20.5,1\nsouth,23.5,3\nnorth,22,2\n")
    schema, stats = profile_csv(data)
    assert schema["properties"] == {
        "zone": {"type": "string"}, "temperature": {"type": "number"},
        "count": {"type": "integer"},
    }
    assert schema["required"] == ["zone", "temperature", "count"]
    assert schema["additionalProperties"] is False
    assert stats == {"rows": 3, "columns": {
        "zone": {"counts": {"north": 2, "south": 1}},
        "temperature": {"min": 20.5, "max": 23.5, "mean": 22},
        "count": {"min": 1, "max": 3, "mean": 2},
    }}


@pytest.mark.parametrize("text", [
    "", "a,b\n", "a,a\n1,2\n", "a,\n1,2\n", "a,b\n1\n",
    "a,b\n1,2,3\n", "a,b\n1, \n", "a\nNaN\n", "a\ninf\n", "a\n1e999\n",
])
def test_reject_invalid_csv(tmp_path, text):
    data = tmp_path / "bad.csv"
    data.write_text(text)
    with pytest.raises(ValueError):
        profile_csv(data)


def test_persistent_lineage_and_run_isolation(tmp_path):
    source = tmp_path / "source.csv"
    source.write_bytes(DATA.read_bytes())
    root = tmp_path / "artifacts"
    first = run_profile(source, root, "first")
    source.write_text(source.read_text().replace("20.5", "30.5"))
    second = run_profile(source, root, "second")
    assert query_run(root, "first") == first
    assert first["state"] == second["state"] == "COMPLETE"
    assert first["execution_id"] != second["execution_id"]
    assert first["inputs"][0]["sha256"] != second["inputs"][0]["sha256"]
    assert Path(first["inputs"][0]["uri"]).read_bytes() == DATA.read_bytes()
    assert {x["type"] for x in first["outputs"]} == {"Schema", "Statistics"}
    for report in (first, second):
        for output in report["outputs"]:
            trace = trace_artifact(root, output["id"])
            assert trace["execution_id"] == report["execution_id"]
            assert trace["inputs"] == report["inputs"]
            assert trace["artifact"] == output

    store = open_store(root)
    context = store.get_context_by_type_and_name("Run", "first")
    assert {a.id for a in store.get_artifacts_by_context(context.id)} == {
        a["id"] for a in first["inputs"] + first["outputs"]
    }
    events = store.get_events_by_execution_ids([first["execution_id"]])
    assert sum(e.type == pb.Event.INPUT for e in events) == 1
    assert sum(e.type == pb.Event.OUTPUT for e in events) == 2


def test_failed_execution_retains_input_and_error(tmp_path):
    data = tmp_path / "invalid.csv"
    data.write_text("zone,temperature\nnorth,NaN\n")
    root = tmp_path / "artifacts"
    with pytest.raises(ValueError, match="nonfinite"):
        run_profile(data, root, "bad-data")
    report = query_run(root, "bad-data")
    assert report["state"] == "FAILED"
    assert "nonfinite" in report["error"]
    assert len(report["inputs"]) == 1
    assert report["outputs"] == []
    assert not (root / "bad-data" / "schema.json").exists()
    assert run_profile(DATA, root, "recovered")["state"] == "COMPLETE"


def test_duplicate_run_does_not_overwrite(tmp_path):
    root = tmp_path / "artifacts"
    original = run_profile(DATA, root, "repeat")
    with pytest.raises(ValueError, match="already exists"):
        run_profile(DATA, root, "repeat")
    assert query_run(root, "repeat") == original
    assert len(open_store(root).get_executions()) == 1


def test_bad_run_id_and_missing_input_create_no_store(tmp_path):
    root = tmp_path / "artifacts"
    with pytest.raises(ValueError, match="Run ID"):
        run_profile(DATA, root, "../escape")
    with pytest.raises(FileNotFoundError):
        run_profile(tmp_path / "missing.csv", root, "missing")
    assert not root.exists()


def test_queries_reject_unknown_ids_without_creating_store(tmp_path):
    root = tmp_path / "artifacts"
    with pytest.raises(FileNotFoundError):
        query_run(root, "missing")
    assert not root.exists()
    report = run_profile(DATA, root, "known")
    with pytest.raises(ValueError, match="Unknown run"):
        query_run(root, "unknown")
    with pytest.raises(ValueError, match="Unknown artifact"):
        trace_artifact(root, 999999)
    with pytest.raises(ValueError, match="producing execution"):
        trace_artifact(root, report["inputs"][0]["id"])


def test_tampered_artifact_is_detected(tmp_path):
    root = tmp_path / "artifacts"
    report = run_profile(DATA, root, "original")
    Path(report["outputs"][0]["uri"]).write_text("{}")
    with pytest.raises(ValueError, match="checksum mismatch"):
        query_run(root, "original")


def test_cli_persists_across_processes(tmp_path):
    root = tmp_path / "artifacts"

    def cli(*args):
        return subprocess.run(
            [sys.executable, "-m", "src", *args, "--root", str(root)],
            cwd=DATA.parents[1], text=True, capture_output=True,
        )

    run = cli("run", "--run-id", "cli-demo")
    assert run.returncode == 0, run.stderr
    query = cli("query", "--run-id", "cli-demo")
    assert query.returncode == 0, query.stderr
    report = json.loads(query.stdout)
    assert json.loads(run.stdout) == report
    schema_id = next(a["id"] for a in report["outputs"] if a["type"] == "Schema")
    trace = cli("trace", "--artifact-id", str(schema_id))
    assert trace.returncode == 0, trace.stderr
    assert json.loads(trace.stdout)["inputs"] == report["inputs"]
    duplicate = cli("run", "--run-id", "cli-demo")
    assert duplicate.returncode == 1
    assert "already exists" in duplicate.stderr
