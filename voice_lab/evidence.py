"""Durable Voice Lab attempt artifacts and registered result checks."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from collections.abc import Sequence
import tempfile

from .corpus import BaselineSchedule
from .runtime import ResourceSample, nearest_rank
from .metrics import validate_metrics


_RESOURCE_COLUMNS = tuple(ResourceSample.__dataclass_fields__)
_TERMINAL_SUCCESS_EVENTS = frozenset(("completed", "succeeded"))
_TERMINAL_FAILURE_EVENTS = frozenset(("failed",))
_NON_METRIC_FIELDS = frozenset(("event", "trial_id", "phase", "failure", "message"))
_WARM_CATEGORY_COUNTS = {"direct": 10, "ordinary": 10, "multi_clause": 5, "interrupt": 5}


@dataclass(frozen=True)
class AttemptStore:
    """One new attempt directory whose trial log is append-only."""

    path: Path

    @classmethod
    def create(cls, root: Path, now_utc: datetime, run_id: str) -> AttemptStore:
        if now_utc.tzinfo is None:
            raise ValueError("now_utc must be timezone-aware")
        normalized_run_id = run_id.strip()
        if not normalized_run_id or Path(normalized_run_id).name != normalized_run_id:
            raise ValueError("run_id must be a single non-empty path component")
        timestamp = now_utc.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = Path(root) / f"{timestamp}-{normalized_run_id}"
        path.mkdir(parents=True, exist_ok=False)
        store = cls(path=path)
        with store._resources_path.open("w", encoding="utf-8", newline="") as output:
            csv.DictWriter(output, fieldnames=_RESOURCE_COLUMNS).writeheader()
            output.flush()
            os.fsync(output.fileno())
        return store

    @property
    def _resources_path(self) -> Path:
        return self.path / "resources.csv"

    @property
    def _trials_path(self) -> Path:
        return self.path / "trials.jsonl"

    def write_environment(self, payload: dict[str, object]) -> None:
        self._write_json("environment.json", payload)

    def append_resource(self, sample: ResourceSample) -> None:
        with self._resources_path.open("a", encoding="utf-8", newline="") as output:
            csv.DictWriter(output, fieldnames=_RESOURCE_COLUMNS).writerow(asdict(sample))
            output.flush()
            os.fsync(output.fileno())

    def append_trial(self, payload: dict[str, object]) -> None:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with self._trials_path.open("a", encoding="utf-8", newline="\n") as output:
            output.write(encoded + "\n")
            output.flush()
            os.fsync(output.fileno())

    def append_result(self, payload: dict[str, object]) -> None:
        """Keep the worker payload even when validation rejects it."""
        with (self.path / "results.jsonl").open("a", encoding="utf-8", newline="\n") as output:
            output.write(json.dumps(_journal_value(payload), sort_keys=True, allow_nan=False) + "\n")
            output.flush()
            os.fsync(output.fileno())

    def write_summary(self, payload: dict[str, object]) -> None:
        self._write_json("summary.json", payload)

    def resource_coverage(self, child_phases: dict[int, str]) -> dict[str, int]:
        """Require valid host telemetry for each owned worker PID and phase."""
        counts = {str(pid): 0 for pid in child_phases}
        required = ("cpu_percent", "gpu_percent", "ram_total_mib",
                    "ram_available_mib", "dedicated_vram_mib", "monotonic_ns")
        with self._resources_path.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                pid = row.get("child_pid")
                if pid not in counts:
                    continue
                try:
                    valid = all(math.isfinite(float(row[name])) and float(row[name]) >= 0 for name in required)
                    valid = valid and row["phase"] == child_phases[int(pid)]
                except (ValueError, TypeError, KeyError):
                    valid = False
                if not valid:
                    raise ValueError(f"invalid resource coverage for child {pid}")
                counts[pid] += 1
        missing = [pid for pid, count in counts.items() if count == 0]
        if missing:
            raise ValueError("missing resource coverage for children: " + ", ".join(missing))
        return counts

    def write_failure(self, kind: str, message: str, phase: str) -> None:
        self._write_json("failure.json", {"kind": kind, "message": message, "phase": phase})

    def _write_json(self, filename: str, payload: dict[str, object]) -> None:
        destination = self.path / filename
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{filename}.", suffix=".tmp", dir=self.path, text=True
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as output:
                json.dump(payload, output, sort_keys=True, separators=(",", ":"))
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise


def summarize_trials(rows: Sequence[dict[str, object]], *, grouped: bool = True) -> dict[str, object]:
    """Summarize completed metrics without erasing scheduled or failed trials."""
    scheduled: set[str] = set()
    completed: set[str] = set()
    failed: set[str] = set()
    metrics: dict[str, list[float]] = {}

    for index, row in enumerate(rows):
        trial_id = _trial_key(row, index)
        event = row.get("event")
        if event == "scheduled":
            scheduled.add(trial_id)
        elif event in _TERMINAL_SUCCESS_EVENTS:
            completed.add(trial_id)
            for name, value in row.items():
                if name in _NON_METRIC_FIELDS or isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    metrics.setdefault(name, []).append(float(value))
        elif event in _TERMINAL_FAILURE_EVENTS:
            failed.add(trial_id)

    denominator = len(scheduled | completed | failed)
    summary: dict[str, object] = {
        "scheduled_count": denominator,
        "completed_count": len(completed),
        "failed_count": len(failed),
        "success_rate": 0.0 if denominator == 0 else len(completed) / denominator,
    }
    metric_summaries = {
        name: _metric_summary(values, denominator) for name, values in sorted(metrics.items())
    }
    summary["metrics"] = metric_summaries
    summary.update(metric_summaries)
    if grouped:
        summary["aggregate_scope"] = "all_selected_trials"
        for field in ("phase", "category"):
            names = sorted({str(row[field]) for row in rows if field in row})
            summary[f"by_{field}"] = {
                name: summarize_trials([row for row in rows if row.get(field) == name], grouped=False)
                for name in names
            }
    return summary


def _journal_value(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return {"invalid_number": str(value)}
    if isinstance(value, dict):
        return {key: _journal_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_journal_value(item) for item in value]
    return value


def _trial_key(row: dict[str, object], index: int) -> str:
    trial_id = row.get("trial_id")
    if isinstance(trial_id, str) and trial_id:
        return trial_id
    return f"__unidentified_{index}"


def _metric_summary(values: list[float], denominator: int) -> dict[str, float | int]:
    return {
        "count": len(values),
        "denominator": denominator,
        "min": min(values),
        "p50": nearest_rank(values, 50.0),
        "p95": nearest_rank(values, 95.0),
        "max": max(values),
    }


def validate_attempt(
    schedule: BaselineSchedule,
    trial_events: Sequence[dict[str, object]],
    mode: str,
) -> list[str]:
    """Return every reason a registered smoke or full attempt cannot be accepted."""
    errors = _registered_schedule_errors(schedule) if mode == "full" else []
    expected = _expected_trials(schedule, mode)
    if expected is None:
        if mode in {"smoke", "hardware_smoke"}:
            return [*errors, "registered smoke requires one cold, direct, multi_clause, and interrupt trial"]
        return [*errors, f"unsupported baseline mode: {mode}"]

    expected_phases = {trial_id: phase for trial_id, phase in expected}
    events_by_trial: dict[str, list[dict[str, object]]] = {}
    for event in trial_events:
        trial_id = event.get("trial_id")
        phase = event.get("phase")
        if not isinstance(trial_id, str) or not trial_id:
            errors.append("trial event is missing trial_id")
            continue
        expected_phase = expected_phases.get(trial_id)
        if expected_phase is None:
            errors.append(f"unexpected trial {trial_id}")
            continue
        if phase != expected_phase:
            errors.append(f"trial {trial_id} has phase {phase!r}, expected {expected_phase!r}")
        events_by_trial.setdefault(trial_id, []).append(event)

    for trial_id, _phase in expected:
        events = events_by_trial.get(trial_id, [])
        names = [event.get("event") for event in events]
        if not names:
            errors.append(f"missing scheduled trial {trial_id}")
            continue
        if names == ["scheduled", "failed"] or names == ["scheduled", "started", "failed"]:
            errors.append(f"trial {trial_id} failed")
            continue
        if names != ["scheduled", "started", "completed"]:
            errors.append(f"trial {trial_id} has incomplete or invalid transition {names!r}")
        else:
            errors.extend(f"trial {trial_id}: {error}" for error in validate_metrics(events[-1]))
    return errors


def _expected_trials(schedule: BaselineSchedule, mode: str) -> tuple[tuple[str, str], ...] | None:
    if mode in {"smoke", "hardware_smoke"}:
        selected = [*schedule.cold[:1]]
        for category in ("direct", "multi_clause", "interrupt"):
            trial = next((item for item in schedule.warm if item.category == category), None)
            if trial is None:
                return None
            selected.append(trial)
        return tuple(
            (trial.trial_id, "cold" if index == 0 else "warm")
            for index, trial in enumerate(selected)
        )
    if mode == "full":
        return tuple((trial.trial_id, "cold") for trial in schedule.cold) + tuple(
            (trial.trial_id, "warm") for trial in schedule.warm
        )
    return None


def _registered_schedule_errors(schedule: BaselineSchedule) -> list[str]:
    errors: list[str] = []
    if schedule.protocol_version != 1:
        errors.append("registered schedule requires protocol_version 1")
    if len(schedule.cold) != 5:
        errors.append("registered schedule requires exactly 5 cold trials")
    if len(schedule.warm) != 30:
        errors.append("registered schedule requires exactly 30 warm trials")
    counts = {category: sum(trial.category == category for trial in schedule.warm) for category in _WARM_CATEGORY_COUNTS}
    if counts != _WARM_CATEGORY_COUNTS:
        errors.append("registered warm category counts are invalid")
    trial_ids = [trial.trial_id for trial in (*schedule.cold, *schedule.warm)]
    if len(trial_ids) != len(set(trial_ids)):
        errors.append("registered schedule has duplicate trial ids")
    return errors


def comparison_compatibility(
    left: dict[str, object],
    right: dict[str, object],
    intended_variable: str,
) -> tuple[bool, tuple[str, ...]]:
    """Reject comparisons that change anything except the named config variable."""
    reasons: list[str] = []
    for field in ("protocol_version", "corpus_hash", "schedule_hash", "thresholds"):
        if field not in left or field not in right:
            reasons.append(f"missing {field}")
        elif left[field] != right[field]:
            reasons.append(f"{field} differs")

    left_config = left.get("config")
    right_config = right.get("config")
    if not isinstance(left_config, dict) or not isinstance(right_config, dict):
        reasons.append("missing config")
    else:
        reduced_left = _without_config_field(left_config, intended_variable)
        reduced_right = _without_config_field(right_config, intended_variable)
        if reduced_left != reduced_right:
            reasons.append("non-experimental config differs")
    return not reasons, tuple(reasons)


def _without_config_field(config: dict[str, object], field: str) -> dict[str, object]:
    copied = json.loads(json.dumps(config))
    cursor: object = copied
    segments = field.split(".")
    for segment in segments[:-1]:
        if not isinstance(cursor, dict) or segment not in cursor:
            return copied
        cursor = cursor[segment]
    if isinstance(cursor, dict):
        cursor.pop(segments[-1], None)
    return copied
