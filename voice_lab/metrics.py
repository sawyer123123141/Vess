"""Shared metric contract for worker and parent acceptance checks."""

import math


TEXT_METRICS = frozenset(("transcript", "response_text"))
INTEGER_METRICS = frozenset((
    "response_characters", "response_words", "synthesized_frames",
    "synthesized_sample_rate", "submission_perf_counter_ns", "player_perf_counter_ns",
    "first_silent_player_wall_ns", "render_missed_deadlines",
))
NUMBER_METRICS = frozenset((
    "word_error_rate", "synthesized_audio_seconds", "synthesized_rtf", "transcription_ms",
    "llm_first_clause_ms", "tts_worker_wait_ms", "tts_first_synthesis_ms",
    "first_silent_player_ms", "total_model_pipeline_ms", "render_p95_ms",
))
REQUIRED_METRICS = TEXT_METRICS | INTEGER_METRICS | NUMBER_METRICS


def validate_metrics(metrics: object) -> list[str]:
    if not isinstance(metrics, dict):
        return ["missing metrics object"]
    errors = [f"missing metric {name}" for name in sorted(REQUIRED_METRICS - metrics.keys())]
    for name in REQUIRED_METRICS & metrics.keys():
        value = metrics[name]
        if name in TEXT_METRICS:
            valid = isinstance(value, str) and bool(value.strip())
        elif name in INTEGER_METRICS:
            valid = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else:
            valid = (isinstance(value, (int, float)) and not isinstance(value, bool)
                     and math.isfinite(value) and value >= 0)
        if not valid:
            errors.append(f"invalid metric {name}")
    if metrics.get("playback_boundary") != "silent_player_call":
        errors.append("invalid playback boundary")
    if not errors:
        if metrics["player_perf_counter_ns"] < metrics["submission_perf_counter_ns"]:
            errors.append("negative player timing pair")
        for name in ("synthesized_frames", "synthesized_sample_rate", "synthesized_audio_seconds", "first_silent_player_wall_ns"):
            if metrics[name] <= 0:
                errors.append(f"invalid metric {name}")
        elapsed = (metrics["player_perf_counter_ns"] - metrics["submission_perf_counter_ns"]) / 1_000_000
        if abs(metrics["first_silent_player_ms"] - elapsed) > 0.001:
            errors.append("first_silent_player_ms disagrees with raw timing pair")
    return errors


def validate_result(result: object, trial_id: str, category: str) -> list[str]:
    if not isinstance(result, dict):
        return ["child result must be an object"]
    errors = []
    if result.get("trial_id") != trial_id:
        errors.append("child result trial_id does not match scheduled trial")
    if result.get("status") != "completed":
        errors.append(str(result.get("error") or "trial failed"))
        return errors
    errors.extend(validate_metrics(result.get("metrics")))
    events = result.get("events")
    if not isinstance(events, list) or not events or any(
        not isinstance(row, dict) or not isinstance(row.get("event"), str)
        or not isinstance(row.get("timestamp"), (int, float))
        or isinstance(row.get("timestamp"), bool) or not math.isfinite(row["timestamp"])
        for row in events
    ):
        return [*errors, "missing or invalid lifecycle events"]
    metrics = result.get("metrics")
    if not isinstance(metrics, dict):
        return errors
    primary = metrics.get("primary_generation_id")
    target = metrics.get("replacement_generation_id") if category == "interrupt" else primary
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in (primary, target)):
        return [*errors, "invalid generation identity"]
    required = [("silent_player_call", "generation_id", primary),
                ("generation_playback_drained", "generation_id", target)]
    if category == "interrupt":
        if target == primary:
            errors.append("replacement generation must differ from primary")
        required.extend((
            ("silent_player_call", "generation_id", target),
            ("clause_paused", "generation_id", primary),
            ("barge_in_committed", "generation_id", primary),
            ("generation_cancelled", "expected_generation", primary),
        ))
        if not any(row["event"] in {"stale_tts_skipped", "stale_response_cancelled"}
                   and row.get("generation_id") == primary for row in events):
            errors.append("missing primary stale-release evidence")
    for event, key, generation in required:
        if not any(row["event"] == event and row.get(key) == generation for row in events):
            errors.append(f"missing matching {event} evidence")
    return errors
