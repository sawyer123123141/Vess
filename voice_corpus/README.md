# Vess Voice Corpus

Voice Lab replays local WAV files so endpointing and Whisper changes are compared against identical speech instead of requiring a new live conversation for every setting.

## Audio contract

V1 intentionally accepts one simple format:

- WAV
- mono
- 16,000 Hz
- 16-bit PCM

The lab does not resample or download audio. Convert clips once before adding them here so format conversion cannot silently change between benchmark runs.

Files may come from:

- the owner's real microphone
- synthetic fixtures
- public speech datasets such as Common Voice or LibriSpeech, after conversion to the format above

Keep `source` accurate in the manifest. Owner speech and public speech should be reported separately when choosing Vess settings because general benchmark accuracy is not a substitute for working well for the person who actually uses Vess.

Public dataset audio is local benchmark input, not repository content. The repo already ignores `*.wav`; keep downloaded/converted clips uncommitted and follow the source dataset's current license and distribution terms rather than mirroring a dataset through this repository.

## Suggested first owner recordings

Start with roughly 15-25 clips, not hundreds. Add a new clip when a real failure exposes a missing case.

Useful coverage:

- very short replies: `yes`, `no`, `mhm`
- ordinary one-sentence requests
- longer requests
- natural hesitation before continuing
- a deliberate mid-sentence thinking pause
- filler words such as `uh` / `um`
- quiet speech
- faster speech
- wake phrase plus request
- follow-up without a wake phrase
- punctuation-heavy / comma-heavy sentence
- question intonation
- speech with normal room noise
- the exact wording of any future Whisper failure worth preserving

Do not perform the recordings like a benchmark announcer. The owner corpus is valuable specifically because it captures normal speech habits.

## Manifest

Each manifest item supports:

```json
{
  "id": "owner-hesitation-01",
  "audio": "owner-hesitation-01.wav",
  "transcript": "I was wondering actually tell me why the sky changes color",
  "expected_utterances": 1,
  "source": "owner",
  "tags": ["hesitation", "mid_sentence_pause"],
  "expression": "curious",
  "intensity": 0.55
}
```

`expression` and `intensity` do not change TTS behavior in Voice Lab v1. They are preserved so the next expressive-voice pass can render identical text/cue pairs for A/B listening tests without replacing the corpus format.

See `manifest.example.json` for a complete example.

## Commands

### Reproducible baseline sequence

Run these from the repository root, in order. Recording is the only interactive
step and is normally done once; omit `--replace` so existing owner WAVs cannot
be overwritten accidentally.

```powershell
Copy-Item voice_corpus/manifest.example.json voice_corpus/manifest.json
python tools/voice_lab.py record --manifest voice_corpus/manifest.json
python tools/voice_lab.py baseline --manifest voice_corpus/manifest.json --dry-run
python tools/voice_lab.py baseline --manifest voice_corpus/manifest.json --smoke
python tools/voice_lab.py baseline --manifest voice_corpus/manifest.json
```

`record` exits 0 after every owner row was recorded or deliberately skipped.
Bad/empty/clipped captures are rejected before replacement. Use `--replace`
only when you intentionally want to rerecord existing owner WAVs.

`--dry-run` validates the manifest, WAV format, clean tracked tree (a local
`config.json` change is allowed), required executables, installed Ollama model,
offline model caches, and artifact writes. Exit 0 means preflight is valid. It
does not start a model child, wait for an idle window, play sound, or run a
trial.

`--smoke` runs one cold trial plus the first registered direct, multi-clause,
and interruption trials in one warm child. Exit 0 requires all four trials and
cleanup to validate. Only then run the command without a mode flag: the full
baseline uses five separate cold children and one warm child containing all 30
registered warm trials. Exit 0 requires all 35 trials and cleanup to validate.

Every attempt is preserved under
`artifacts/voice-lab/baseline/<UTC timestamp>-<run id>/`:

- `environment.json` — immutable inputs, hashes, versions, hardware, Git state,
  mode, and thresholds
- `resources.csv` — idle-gate and continuous CPU/RAM/GPU samples
- `trials.jsonl` — append-only scheduled/started/completed/failed trial events
- `summary.json` — distributions, completion counts, and `valid`

A failed attempt also has `failure.json`. Common non-zero categories are a
missing/invalid WAV, dirty tracked file other than `config.json`, absent local
model/cache or executable, lock conflict, contaminated idle window, child/trial
failure, missing clock metric, evidence mismatch, or cleanup failure. Never
delete or selectively rerun rows to hide a failed attempt; fix the cause and
start a new run ID.

The latency boundary is `silent_player_call`: the moment production PCM reaches
the lab's silent real-time player. It is deliberately not labeled DAC onset,
because the repeatable benchmark opens no speaker device. After a valid full
baseline, start ordinary Vess once and confirm the configured microphone,
audible speaker playback, interruption replacement, and responsive face. That
single live check covers physical behavior the headless metric cannot.

The supervisor does not close unrelated applications to manufacture a score.
It waits for the registered idle window instead. It stops only the configured
Ollama model before a cold trial, terminates only child processes it created,
and stops `ollama serve` only if it started that server itself.

To compare an intentional config change, label it explicitly, for example:

```powershell
python tools/voice_lab.py baseline --manifest voice_corpus/manifest.json --intended-variable voice.engine
```

All other inputs must remain compatible between attempts.

Endpoint sweep:

```powershell
python tools/voice_lab.py endpoint --manifest voice_corpus/manifest.json --silence 0.30 0.35 0.40 0.45
```

Whisper beam comparison:

```powershell
python tools/voice_lab.py whisper --manifest voice_corpus/manifest.json --beam-size 1 3 5
```

TTS benchmark:

```powershell
python tools/voice_lab.py tts --engine chatterbox_turbo --runs 3
```

Deterministic real-hardware cancellation benchmark:

```powershell
python tools/voice_lab.py cancel --engine chatterbox_turbo --text "This is a deliberately longer synthesis request so cancellation can happen during generation." --after-ms 50 100 250 500
```

Results are written under `artifacts/voice-lab/`. Human listening remains the authority for prosody and naturalness; Voice Lab exists to make the objective parts repeatable and to narrow subjective comparisons to a small set of identical WAVs.
