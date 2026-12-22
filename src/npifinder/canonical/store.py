"""Read a slice and keep the result of a run as CSV and JSON files."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

from ..pipeline import read_csv
from ..stress import as_dicts
from .pipeline import Run
from .slice import Slice, write_slice
from .survivorship import COLUMNS, Bands, Canonical

_INPUTS = "inputs"


def read_slice(directory: Path) -> Slice:
    """The tables ``write_slice`` wrote to ``directory``."""
    taxonomy = {
        row["source_value"]: row["standard"]
        for row in as_dicts(read_csv(directory / "taxonomy.csv"))[1]
    }
    return Slice(
        records=read_csv(directory / "records.csv"),
        verified=read_csv(directory / "verified.csv"),
        holdout=read_csv(directory / "holdout.csv"),
        answer_key=read_csv(directory / "answer_key.csv"),
        feeds=read_csv(directory / "feeds.csv"),
        taxonomy=taxonomy,
        registry=read_csv(directory / "npi_registry.csv"),
    )


def save_run(run: Run, directory: Path) -> None:
    """Write everything the next run needs, and the tables to look at."""
    directory.mkdir(parents=True, exist_ok=True)
    write_slice(run.inputs, directory / _INPUTS)
    for name in COLUMNS:
        getattr(run.canonical, name).to_csv(directory / f"{name}.csv", index=False)
    run.matches.to_csv(directory / "matches.csv", index=False)
    run.exceptions.to_csv(directory / "exceptions.csv", index=False)
    run.decisions.to_csv(directory / "decisions.csv", index=False)
    log = {
        "as_of": run.as_of.isoformat(),
        "bands": asdict(run.bands),
        "summary": run.summary,
    }
    (directory / "run.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    (directory / "answers.json").write_text(json.dumps(run.answers), encoding="utf-8")


def load_run(directory: Path) -> Run:
    """The run that ``save_run`` wrote to ``directory``."""
    log = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    answers = json.loads((directory / "answers.json").read_text(encoding="utf-8"))
    tables = {name: read_csv(directory / f"{name}.csv") for name in COLUMNS}
    return Run(
        inputs=read_slice(directory / _INPUTS),
        matches=read_csv(directory / "matches.csv"),
        canonical=Canonical(**tables),
        exceptions=read_csv(directory / "exceptions.csv"),
        summary=log["summary"],
        as_of=date.fromisoformat(log["as_of"]),
        bands=Bands(**log["bands"]),
        decisions=read_csv(directory / "decisions.csv"),
        answers=answers,
    )
