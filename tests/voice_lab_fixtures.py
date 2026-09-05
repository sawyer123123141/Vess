"""Complete deterministic worker evidence for supervisor boundary tests."""


def completed_metrics(wall_ns=1_003_000_000):
    return {
        "playback_boundary": "silent_player_call",
        "primary_generation_id": 1,
        "replacement_generation_id": 3,
        "transcript": "Hey Vess do this.",
        "word_error_rate": 0.0,
        "response_text": "Okay.",
        "response_characters": 5,
        "response_words": 1,
        "synthesized_frames": 2400,
        "synthesized_sample_rate": 24000,
        "synthesized_audio_seconds": 0.1,
        "synthesized_rtf": 0.1,
        "transcription_ms": 0.2,
        "llm_first_clause_ms": 0.3,
        "tts_worker_wait_ms": 0.1,
        "tts_first_synthesis_ms": 10.0,
        "submission_perf_counter_ns": 1_000_000,
        "player_perf_counter_ns": 2_000_000,
        "first_silent_player_wall_ns": wall_ns,
        "first_silent_player_ms": 1.0,
        "total_model_pipeline_ms": 101.0,
        "render_p95_ms": 0.1,
        "render_missed_deadlines": 0,
    }


def completed_events():
    return [
        {"event": "silent_player_call", "generation_id": 1, "timestamp": 0.002},
        {"event": "generation_playback_drained", "generation_id": 1, "timestamp": 0.1},
        {"event": "clause_paused", "generation_id": 1, "timestamp": 0.01},
        {"event": "barge_in_committed", "generation_id": 1, "timestamp": 0.02},
        {"event": "generation_cancelled", "expected_generation": 1, "timestamp": 0.02},
        {"event": "stale_tts_skipped", "generation_id": 1, "timestamp": 0.03},
        {"event": "silent_player_call", "generation_id": 3, "timestamp": 0.04},
        {"event": "generation_playback_drained", "generation_id": 3, "timestamp": 0.101},
    ]
