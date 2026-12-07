"""Record a CSV profiling run and retrieve its lineage from real MLMD events."""

import hashlib
import json
import re
import shutil
from pathlib import Path

from ml_metadata import metadata_store
from ml_metadata.proto import metadata_store_pb2 as pb

from .profile import profile_csv


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_store(root: Path, *, create: bool = False):
    database = root.resolve() / "metadata.sqlite"
    if create:
        database.parent.mkdir(parents=True, exist_ok=True)
    elif not database.is_file():
        raise FileNotFoundError(f"Metadata database does not exist: {database}")
    config = pb.ConnectionConfig()
    config.sqlite.filename_uri = str(database)
    config.sqlite.connection_mode = (
        pb.SqliteMetadataSourceConfig.READWRITE_OPENCREATE
        if create else pb.SqliteMetadataSourceConfig.READONLY
    )
    return metadata_store.MetadataStore(config)


def register_types(store):
    artifact_types = {}
    for name in ("Dataset", "Schema", "Statistics"):
        definition = pb.ArtifactType(name=name)
        definition.properties["sha256"] = pb.STRING
        artifact_types[name] = store.put_artifact_type(definition)
    execution_type = store.put_execution_type(pb.ExecutionType(name="CSVProfiling"))
    context_type = store.put_context_type(pb.ContextType(name="Run"))
    return artifact_types, execution_type, context_type


def record_artifact(store, type_id, path, execution_id, context_id, event_type):
    artifact = pb.Artifact(type_id=type_id, uri=str(path.resolve()), state=pb.Artifact.LIVE)
    artifact.properties["sha256"].string_value = checksum(path)
    artifact.id = store.put_artifacts([artifact])[0]
    store.put_events([pb.Event(
        artifact_id=artifact.id, execution_id=execution_id, type=event_type
    )])
    store.put_attributions_and_associations(
        [pb.Attribution(artifact_id=artifact.id, context_id=context_id)], []
    )
    return artifact.id


def run_profile(data: Path, root: Path, run_id: str) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
        raise ValueError("Run ID must be 1–64 letters, digits, underscores or hyphens")
    data = data.resolve()
    if not data.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {data}")
    root = root.resolve()
    store = open_store(root, create=True)
    types, execution_type, context_type = register_types(store)
    if store.get_context_by_type_and_name("Run", run_id):
        raise ValueError(f"Run already exists: {run_id}; choose a new run ID")
    run_dir = root / run_id
    run_dir.mkdir()  # Exclusive: never overwrite an earlier run's files.
    context = pb.Context(type_id=context_type, name=run_id)
    context.id = store.put_contexts([context])[0]
    execution = pb.Execution(type_id=execution_type, last_known_state=pb.Execution.RUNNING)
    execution.custom_properties["profiler_version"].string_value = "1"
    execution.id = store.put_executions([execution])[0]
    store.put_attributions_and_associations(
        [], [pb.Association(execution_id=execution.id, context_id=context.id)]
    )
    try:
        snapshot = run_dir / "input.csv"
        shutil.copyfile(data, snapshot)
        record_artifact(store, types["Dataset"], snapshot, execution.id, context.id, pb.Event.INPUT)
        schema, statistics = profile_csv(snapshot)
        outputs = (("Schema", "schema.json", schema), ("Statistics", "statistics.json", statistics))
        for kind, filename, content in outputs:
            path = run_dir / filename
            path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            record_artifact(store, types[kind], path, execution.id, context.id, pb.Event.OUTPUT)
        execution.last_known_state = pb.Execution.COMPLETE
        store.put_executions([execution])
    except Exception as error:
        execution.last_known_state = pb.Execution.FAILED
        execution.custom_properties["error"].string_value = f"{type(error).__name__}: {error}"
        store.put_executions([execution])
        raise
    return query_run(root, run_id)


def describe_artifact(store, artifact_id: int) -> dict:
    artifact = store.get_artifacts_by_id([artifact_id])[0]
    kind = store.get_artifact_types_by_id([artifact.type_id])[0].name
    expected = artifact.properties["sha256"].string_value
    path = Path(artifact.uri)
    if checksum(path) != expected:
        raise ValueError(f"Artifact checksum mismatch: {path}")
    return {"id": artifact.id, "type": kind, "uri": artifact.uri, "sha256": expected}


def query_run(root: Path, run_id: str) -> dict:
    store = open_store(root)
    context = store.get_context_by_type_and_name("Run", run_id)
    if context is None:
        raise ValueError(f"Unknown run: {run_id}")
    executions = store.get_executions_by_context(context.id)
    if len(executions) != 1:
        raise ValueError(f"Expected one profiling execution for run {run_id}")
    execution = executions[0]
    events = store.get_events_by_execution_ids([execution.id])
    report = {
        "run_id": context.name,
        "execution_id": execution.id,
        "state": pb.Execution.State.Name(execution.last_known_state),
        "inputs": [describe_artifact(store, e.artifact_id) for e in events if e.type == pb.Event.INPUT],
        "outputs": [describe_artifact(store, e.artifact_id) for e in events if e.type == pb.Event.OUTPUT],
    }
    if "error" in execution.custom_properties:
        report["error"] = execution.custom_properties["error"].string_value
    return report


def trace_artifact(root: Path, artifact_id: int) -> dict:
    """Follow output -> producing execution -> inputs; never assume event order."""
    store = open_store(root)
    artifacts = store.get_artifacts_by_id([artifact_id])
    if not artifacts:
        raise ValueError(f"Unknown artifact: {artifact_id}")
    producers = {
        e.execution_id for e in store.get_events_by_artifact_ids([artifact_id])
        if e.type == pb.Event.OUTPUT
    }
    if len(producers) != 1:
        raise ValueError(f"Artifact {artifact_id} must have exactly one producing execution")
    execution_id = producers.pop()
    execution = store.get_executions_by_id([execution_id])[0]
    events = store.get_events_by_execution_ids([execution_id])
    return {
        "artifact": describe_artifact(store, artifact_id),
        "execution_id": execution_id,
        "state": pb.Execution.State.Name(execution.last_known_state),
        "inputs": [describe_artifact(store, e.artifact_id) for e in events if e.type == pb.Event.INPUT],
    }
