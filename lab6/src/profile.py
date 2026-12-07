"""Infer a simple row schema and column statistics from a small CSV."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean


def profile_csv(path: Path) -> tuple[dict, dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle, strict=True)
        headers = next(reader, [])
        if not headers or any(not h.strip() for h in headers):
            raise ValueError("CSV must have nonempty column names")
        if len(headers) != len(set(headers)):
            raise ValueError("CSV column names must be unique")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV must contain at least one data row")
    for index, row in enumerate(rows, start=2):
        if len(row) != len(headers) or any(not v.strip() for v in row):
            raise ValueError(f"CSV row {index} has missing or extra values")

    properties, columns = {}, {}
    for index, name in enumerate(headers):
        values = [row[index].strip() for row in rows]
        numbers = []
        for value in values:
            try:
                number = float(value)
            except ValueError:
                continue
            if not math.isfinite(number):
                raise ValueError(f"Column {name} contains a nonfinite number")
            numbers.append(number)
        if len(numbers) == len(values):
            kind = "integer" if all(n.is_integer() for n in numbers) else "number"
            properties[name] = {"type": kind}
            columns[name] = {
                "min": min(numbers), "max": max(numbers), "mean": mean(numbers)
            }
        else:
            properties[name] = {"type": "string"}
            columns[name] = {"counts": dict(sorted(Counter(values).items()))}

    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": properties,
        "required": headers,
        "additionalProperties": False,
    }
    return schema, {"rows": len(rows), "columns": columns}
