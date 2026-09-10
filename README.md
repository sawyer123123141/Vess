# Vess

An ambient AI that lives on a wall. A 64x64 LED face that watches the room,
listens, remembers, and occasionally speaks first. Runs entirely locally.

Named for nothing in particular. It's a presence, not an acronym.

## Status

Pre-alpha. See `STATUS.md`.

## Design

See `PLAN.md` for architecture, and `CLAUDE.md` for working conventions.

The short version: a YOLO detector and a mic run continuously and write into a
single `State` object. A 30fps loop renders a face from that state and never
blocks. When spoken to, it captures a frame, transcribes, asks a local model,
and speaks back — streaming audio at clause boundaries so it starts talking
before it's finished thinking.

The model never composes commands. It selects from a closed registry.

## Stack

Ollama (qwen2.5:7b) · faster-whisper · Kokoro TTS · YOLO · Pimoroni
Interstate 75 W driving a 64x64 HUB75 panel.

## Running

```
pip install -r requirements.txt
python main.py
```

Opens a config UI at `http://localhost:8080` with a live face preview. The LED
panel is optional — the preview is the same render path.

## Memory controls

After waking Vess, you can manage lasting local memories directly:

- `Remember that my favorite color is blue.`
- `What do you remember about me?`
- `What do you remember about my dog?`
- `What's my favorite color?`
- `Forget my favorite color.`

Vess confirms a memory only after it is stored. Forgetting requires one clear
match, and broad requests such as `forget everything` are not executed. Lasting
facts, their original user wording, and timestamps remain in the local Vess
database across restarts. Passwords, credentials, and configured sensitive
categories are rejected before storage. Automatic background learning only
examines plausible lasting first-person statements; questions, commands, and
short corrections do not start a fact-extraction request.

## Read-only knowledge lookup

Vess can perform a small first network tool through the same closed registry:

- `Search Wikipedia for Ada Lovelace.`
- `Look up quantum computing on Wikipedia.`

The query goes only to Wikipedia's fixed HTTPS search endpoint. Vess speaks the
result's short description and records its title and source URL in local event
evidence. Requests are capped at 200 characters, responses at 256KB, and the
network wait at four seconds. A newer utterance supersedes the result. This is
a Wikipedia lookup rather than general web browsing. Corrections such as
`No, I meant Ada Lovelace` rerun the source lookup. A short chain of corrections
can also reuse the prior phrase, so spelling `No, A-D-A` after a recognition
mistake corrects the matching word without dropping into ordinary chat. Normal
conversation ends that correction context.
