# Baseline hardening implementation plan

**Goal:** Make the approved first three review fixes without changing live behavior or owner inputs.

**Architecture:** Keep production voice and rendering unchanged. Bind benchmark inputs to byte hashes, supervise worker pipes and closure as owned resources, and validate persisted trial evidence at the parent boundary.

**Tech stack:** Python 3.11, standard library, existing unittest fixtures.

**Spec:** `docs/superpowers/specs/2026-09-02-voice-lab-design.md` and the approved September 5 review, findings 1–3.

## Constraints

- Preserve live config.json, voice_corpus/manifest.json, both owner WAVs, both stashes, and existing attempts.
- No push or hardware smoke/full acceptance in this batch.
- Use focused hardware-free tests; no full test-suite rerun.
- Work on codex/benchmark-hardening; leave the owner's local main checkout unchanged.

## 1. Input identity

- [x] Add failing tests: changing WAV bytes must change corpus identity; bytes changed after session construction must be rejected before inference.
- [x] Add config/manifest/schedule/WAV identity capture in corpus.py; verify the same decoded bytes in read_wav.
- [x] Include identity in environment evidence and worker readiness; reject parent/child identity mismatches.
- [x] Run corpus/session and supervisor regressions.

## 2. Owned child lifecycle

- [x] Add failing tests for pre-ready failure/interruption, flooded diagnostics, unsuccessful closure, and final configured-model release.
- [x] Extract process transport into voice_lab/child.py: drain stderr into an attempt log, bound protocol reads, own cleanup immediately after launch, verify closed acknowledgement and successful exit, record escalation.
- [x] Ensure final model release occurs only after a model trial has been attempted, leaving a pre-existing server running.
- [x] Run real lightweight Python child tests and supervisor lifecycle tests; no models or devices.

## 3. Durable validated results

- [x] Add failing tests for wrong result IDs, missing/nonfinite metrics, persisted partial events, and separated phase/category summaries.
- [x] Journal result payloads before validation, validate required metrics and timestamp pairs, retain interrupted/failed outcomes and resource coverage.
- [x] Run evidence, session, supervisor, corpus, adapters, runtime, and CLI tests once integrated.
- [x] Review the final diff, update STATUS.md with exact verification and pending hardware checks, and verify protected file hashes/stashes.
