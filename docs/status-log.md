# Status log

Full history of every session, newest at the top. The short current state lives
in `STATUS.md` at the repo root; add a dated entry here after each step.

## 2026-10-22 — live stages run about 2x their clean cost; contention is the constraint

First live run after the planner change. The planner change did not deliver in
the app, and the reason turns out to apply to every stage.

Live telemetry from one ordinary spoken turn, generation 16:

| value | ms |
|---|---|
| `endpoint_wait_ms` | 458.0 |
| `speech_to_transcript_ms` | 1233.6 |
| `transcription_ms` | 775.6 |
| `turn_plan_ms` | **1238.7** |
| `llm_first_clause_ms` | 1544.6 |
| `tts_first_synthesis_ms` | **2457.7** |
| `tts_gap_ms` | 0.2 |
| `speech_end_to_playback_ms` | 5237.0 |

Against the recorded 5392.6ms before any of this work, end-to-end is
essentially unchanged.

The planner measured 105-193ms standalone through
`tools/measure_planner.py` on the same machine and model, including a run with
four turns of real conversation history, which was *faster* at 7 output tokens
because context makes the model omit mood confidently. Live it was 1238.7ms —
roughly 6-10x its standalone cost.

Chatterbox shows the same pattern. `tools/benchmark_tts.py --engine
chatterbox_turbo --runs 2`, with Vess stopped so nothing else held the GPU:

| text | warm synth ms | RTF |
|---|---|---|
| short (`Sure.`) | 928.8 | 1.290 |
| medium | 1000.3 | 0.544 |
| skeptical | 1233.5 | 0.523 |
| question | 732.1 | 0.590 |
| emphatic | 911.6 | 0.616 |

Clean warm synthesis is 732-1233ms. Live, the same engine measured 2457.7ms,
1863.7ms, and 1865.5ms on clauses of comparable length. About 2x.

So the constraint is not the planner, not Chatterbox, and not model size. With
qwen2.5:7b, CUDA Whisper, and Chatterbox all resident on an 8GB card that
measures 90-96% utilization during generation, every stage runs roughly 2x or
worse against what it costs alone. Optimizing one stage returns a fraction of
the saving because the time reappears as contention.

Two secondary findings from the same benchmark. Chatterbox has a floor of
roughly 750-900ms per clause and scales only weakly with length — `Sure.` costs
928.8ms against 1233.5ms for a full skeptical sentence — so shortening the
first clause is worth a few hundred milliseconds at best, not seconds. And
clause pipelining is already working: `tts_gap_ms` of 0.2 means playback of one
clause runs into the next with no audible hole.

Owner-reported symptoms from the same run, for the record. Perceived delay
between words, which the 0.2ms gap figure says is not a pipeline hole and is
either Chatterbox prosody inside a clause or the 5.2s before speech starts. And
occasional truncated fragments — hearing `sh` at the end of a sentence —
consistent with Chatterbox appending a spurious phoneme that survives trailing
silence trimming, since all three clauses had 145-160ms trimmed.

No change is made on this evidence. `CLAUDE.md` reserves model placement, and
this is the measured end-to-end comparison its next voice performance planning
pass was waiting for. Candidates that pass should be judged against this
5237.0ms baseline and these clean-versus-live ratios, not against standalone
numbers.

Also measured: Whisper cold load was 70965.2ms on the first boot of the day and
25192.8ms on the next, from OS page cache alone. Closing Roblox freed about
2.4GB of VRAM; its usage does not appear in `nvidia-smi --query-compute-apps`
output on this machine because of permissions, so totals rather than
per-process figures are the reliable reading.

## 2026-10-22 — planner stops restating an unchanged mood

The blocking turn planner no longer spends tokens saying that nothing
happened. Its prompt states the current mood and asks for a mood field only
when the turn's emotional meaning should change it, with a worked example of
the ordinary reply. `_decode_turn_plan` accepts an omitted `mood`, resolving it
to the mood already in `State`, and an omitted `tool_call` when `tool_intent`
is false. The previous full shape still decodes, so a model that ignores the
instruction degrades to former behavior rather than failing every turn.

Mood stays where it was: decided before the reply, so it still reaches the
response prompt and the TTS style on the turn that caused it.
`tests/test_llm.py:1145` and `:1190` pass unmodified.

Measured with `tools/measure_planner.py`, three warm runs each, same machine
and model, before and after:

| request | before | after |
|---|---|---|
| `what are you looking at` | 611.8ms / 20 tok | 148.1ms / 7 tok |
| `how has your day been` | 624.7ms / 20 tok | 161.8ms / 7 tok |
| `turn your eyes orange` | 1202.2ms / 35 tok | 570.8ms / 28 tok |
| `that was really frustrating...` | not measured | 388.0ms / 16 tok |

That is 463.7ms, 462.9ms, and 631.4ms off the planner, against a predicted
260-390ms. The prediction was low because tool turns also stopped restating
mood, and because the ordinary reply came out at 7 tokens rather than the
estimated 10. Mood was left out on every ordinary turn across every run and
still changed to `annoyed` on every emotional turn, returning
`{"tool_intent": false, "mood": "annoyed"}` 3/3.

Two intermediate attempts are the reason the prompt and the cap read as they
do, and both were caught by measurement rather than by tests. Without the
worked example the model dropped `tool_intent` entirely and produced a
two-token object that was correctly rejected, so only 1 of 3 ordinary turns
planned at all. With the cap at 48 tokens, tool calls hit the limit exactly and
were being truncated. The cap is now 64; the longest observed legitimate plan
is 28 tokens.

A latent bug was fixed alongside it. The fallback at `brain/llm.py:957`
constructed `TurnPlan("neutral", False, None)`, so a planner timeout or a
rejected plan silently reset a mood the conversation had established. It now
falls back to the mood already in `State`, with tests for both the timeout and
the rejection path.

Planned telemetry distinguishing an omitted mood from a restated one was cut.
`turn_plan_ms` already separates them without new plumbing — roughly 150ms when
mood is omitted against roughly 390ms when it is not — and the measurement tool
reports the distinction directly for tuning.

Suite is 563 tests with one pre-existing failure,
`test_repository_barge_in_config_is_dormant_and_complete`, which asserts
repository config defaults against the owner's uncommitted local
`config.json`. Unrelated to this work.

Still pending: a live-run `turn_plan_ms` comparison, since Ollama serializes
per model and a saving that reappears as queue delay is not a saving; and one
owner acceptance run — an ordinary spoken exchange plus one deliberate
interruption, confirming mood still changes visibly and audibly on the turn
that caused it and that the barge-in sigh still fires. No perceived
responsiveness improvement is claimed until that run.

## 2026-10-22 — planner measured as the dominant pre-response cost

Work resumed after six weeks. No code changed in this session. The session
measured where conversational latency actually goes and produced
`docs/superpowers/specs/2026-10-22-planner-latency-design.md`.

Measurements were taken against the installed `qwen2.5:7b` through the local
Ollama HTTP API on the target machine, using the planner prompt built from the
real `CommandRegistry.catalog()` and `moods.json`. Warm planner calls cost
729.5ms, 626.2ms, and 1014.1ms wall for `what are you looking at`, `how has
your day been`, and `turn your eyes orange`. Prefill was 368-371 tokens in
40.2-48.0ms in every case; output was 25 tokens for the two non-tool turns and
35 tokens for the tool turn. Warm response generation in the same session
measured 742.2-2210.7ms wall at 386 prompt tokens and 23-45 output tokens.

Generation runs at roughly 35-40 tok/s at realistic prompt length, against
47-53 tok/s measured on a 56-token prompt. Prefill is not a bottleneck and the
KV cache is not being thrashed: alternating planner and response prompt shapes
left prefill at 38.7-89.4ms, with one 237.2ms outlier. That hypothesis was
tested and is false.

Essentially all planner cost is output-token generation. The planner emits
`{"mood": "neutral", "tool_intent": false, "tool_call": null}` — 25 tokens —
on every ordinary conversational turn, and it blocks response generation. This
accounts for most of the previously recorded 1360.6ms to first clause.
`turn_plan_ms` at `brain/llm.py:1133` already measures it on live runs.

Two corrections to earlier records. The `3%` GPU utilization figure in
`CLAUDE.md` is an at-rest sample and does not describe load: sustained
generation measured median 95%, mean 89.6%, max 96% utilization. And VRAM with
only the desktop and `qwen2.5:7b` resident measured 7507MiB of 8192MiB, which
is consistent with the recorded 7854MiB full-stack figure. VRAM remains the
binding hardware constraint; compute is not idle during a turn.

Cold figures from this session are recorded as unrepresentative and were
excluded from the analysis: one cold model load measured 53822.5ms, and the
first call on an unseen prompt shape measured 4098.4ms.

The owner's local `config.json` experiment (CUDA Whisper `int8_float16`,
Chatterbox Turbo, barge-in enabled) remains uncommitted and is not promoted to
a default by this session. One test currently fails because it asserts config
defaults against that local file, so 545-green is not the baseline in that
working tree.

One thing this session got wrong and then corrected, recorded so it is not
proposed again. `PLAN.md` says mood is classified after each exchange, and the
first draft of the design treated the pre-reply ordering in the code as drift
to be undone. It is not drift. `output/voice.py:169` reads `state.mood` at
enqueue time and resolves the TTS style from the per-mood `voice` block that
every entry in `moods.json` carries, and `brain/llm.py:1016` gates the barge-in
sigh on the current turn's mood being annoyed. Moving mood after the exchange
would have synthesized every turn in the previous turn's voice and silently
killed the sigh. `tests/test_llm.py:1145` and `:1190` encode the pre-reply
ordering as intended, and `STATUS.md:997` records the owner observing it work.
`PLAN.md` is the older document and should be amended to describe current
behavior.

The accepted design instead keeps mood on the pre-response planner call and
makes the planner omit the mood key unless the mood should change, taking the
common non-tool output from 25 tokens to roughly 10 — about 390ms — with no
intended behavior change. A latent bug was found alongside it: the planner
fallback at `brain/llm.py:957` constructs `TurnPlan("neutral", False, None)`,
so a planner timeout currently resets mood to neutral rather than leaving it
alone.

## 2026-09-12 — expression continuity across a full reply

An expressive delivery cue now carries into later untagged sentences instead
of resetting to neutral at every full stop. A later explicit cue still changes
the delivery, and an unknown reserved cue still falls back to neutral. One-shot
voice events such as a sigh or chuckle are removed after their first clause, so
the expression can continue without replaying the sound.

The response prompt now also tells the model to keep the same delivery across
consecutive sentences unless their emotional meaning clearly changes. This
reduces unnecessary explicit neutral tags while preserving real changes in
tone. The focused conversation module passes 49/49, including cue inheritance,
explicit overrides, neutral fallback, and one-shot event coverage. Hardware
voice and face acceptance remains pending; no subjective improvement is claimed
until the owner hears and sees a multi-sentence reply.

## 2026-09-12 — trailing customer-service filler suppressed

Vess now drops three exact stock closers when they appear only at the end of an
otherwise substantive model response: `Let me know if you need anything else`,
`How can I help`, and `Is there anything else you need`. Punctuation and case do
not affect the exact phrase match. The substantive answer continues streaming
without delay; only a possible closer is held until the next clause establishes
whether it is truly trailing.

The guard keeps a matching phrase when it is the entire response or when real
content follows it, so it cannot silently erase the only answer or a sentence
used in the middle of a response. Suppression records a
`stock_closer_suppressed` diagnostic event. The focused conversation module
passes 48/48, including the three boundary cases. Avoided speech synthesis is an
expected benefit; no hardware latency improvement is claimed until the guard is
observed during a live response. Formal hardware smoke and full acceptance
remain pending.

## 2026-09-12 — exact social replies handled as local reflexes

The accepted reply `You're welcome!` no longer needs a planner or response-model
call when the entire request is `thank you`, `thanks`, or `appreciate it`.
Memory and appearance commands still run first. Mixed requests and gratitude
during a pending command clarification stay on the normal planning path. The
reflex preserves the current mood and continues through the ordinary expressive
voice, delivery-receipt, interruption, and conversation-memory pipeline.

The exact confirmation `exactly right` now follows the same bounded path and
answers only `Good.`. This prevents the previously observed behavior where Vess
treated the confirmation as a new prompt and repeated its Ada Lovelace
explanation. Other acknowledgements remain model-backed because a silent face
reaction was judged potentially ambiguous. Mixed confirmation requests and
pending command context are unchanged.

Diagnostics retain the existing `simple_social_turn` planning-skip event and
add `social_reflex_answered`. Five focused tests cover model bypass, mood
preservation, mixed intent, pending command context, and physical-delivery
accounting. All five pass. Based on the preceding warm live trace, this removes
a 3.003s model wait from that exact gratitude case.

The owner's live retry followed the intended path: `social_reflex_answered` was
recorded, planning remained 0ms, the local clause was ready in 1.1ms, synthesis
took 1.305s, and playback began 2.509s after speech ended. The preceding warm
model-backed gratitude turn began playback in 6.350s, a 3.840s difference in
this before/after observation. Transcription and synthesis times also differed,
so this is hardware acceptance of the behavior rather than a controlled or
general performance benchmark.

After the confirmation addition, the focused conversation module passes 45/45.
The owner's live `exactly right` retry recorded `social_reflex_answered`, kept
planning at 0ms, prepared the local clause in 0.7ms, synthesized it in 0.567s,
and began playback 2.083s after speech ended. The reply was exactly `Good.`;
hardware behavior is accepted without generalizing this single latency sample.

## 2026-09-12 — voice input gated during cold-start prewarm

The first live social-turn check confirmed that the planner fast lane worked,
but exposed startup contention rather than a conversation-routing delay. On the
cold `thank you` turn, planning took 0ms while the LLM took 25.982s to produce
its first clause and speech waited 38.863s for the synthesis worker; playback
began 70.196s after speech ended. The actual synthesis took only 1.287s. The
same turn after startup was warm began playback in 6.350s, with a 3.003s LLM
first clause, 0.2ms worker wait, and 2.493s synthesis. These are observations
from one hardware session, not a general performance benchmark.

Vess now enters an explicit not-ready state before its voice workers start and
discards microphone blocks while transcription and acknowledgement prewarming
own startup resources. The browser reports `Starting — Loading the local
voice.` during this interval. Readiness opens only after the acknowledgement is
cached, or in a recorded degraded state if transcription or prewarming fails,
so startup failure cannot leave Vess permanently deaf. Diagnostics expose the
readiness flag, startup stage, and a `voice_ready` event.

Six focused startup, audio callback, voice prewarm, acknowledgement sample-rate,
and web-status tests pass. The callback gate is a direct boolean read so the
real-time audio callback never waits on the shared state lock. A live cold start
then remained gated through a 96.789s transcription load and a further 215.569s
voice prewarm before recording `voice_ready`; this validates stage progression
and gate release, while also confirming that startup itself remains far too
slow under the observed resource load. User-facing visual feedback still needs
confirmation. Formal hardware smoke and full acceptance remain pending.

A follow-up restart isolated the effect of competing game workloads. The
immediately preceding launch with Roblox/Minecraft activity took about 129s
from process start to `voice_ready`; its reported Whisper load was 11.169s and
the interval from `whisper_ready` to voice prewarm completion was 102.579s.
After Minecraft was closed and a lingering Roblox process was stopped, GPU use
before Vess was 1985/8192MiB. Whisper loaded in 7.885s, voice prewarming then
took 39.357s, and the process reached ready about 55.5s after launch. This
single comparison shows that external GPU pressure greatly amplified the
observed delay, while the remaining clean cold-start time still warrants later
work. Vess was left running and ready.

## 2026-09-12 — narrow social turns bypass turn planning

Turn planning remained a structural one-to-five-second cost on simple social
turns where no tool or mood classification was needed. A bounded social fast
lane now recognizes only complete greetings, gratitude, acknowledgements, and
personal check-ins such as `hello`, `thanks`, `sounds good`, and `how are you
feeling?`. These turns retain Vess's current mood, continue through normal
response generation and expressive delivery, and record the skip reason and
social category in diagnostics.

Memory commands, direct memory answers, explicit commands, and contextual
corrections still run before this fast lane. Mixed requests, factual questions,
possible actions, and any turn following a pending appearance clarification
continue through the validated planner. Regression cases cover the observed Ada
lookup shape, social wording combined with search or appearance actions, and a
bare acknowledgement while a tool value is still pending. The expanded focused
conversation, command, memory, interruption, and delivery set passes 180/180.
No end-to-end speed improvement is claimed until the new path is observed on
the owner's hardware. Formal hardware smoke and full acceptance remain pending.

## 2026-09-12 — ineffective first-transcription warm-up removed

Read-only aggregation of persisted latency rows across ten sessions confirmed a
repeatable cold-turn transcription gap. First valid transcriptions had a 2.307s
median and 1.300 median real-time factor; the eighteen later turns had a 0.337s
median and 0.217 median real-time factor. Median utterance duration differed by
only 0.390s, so input length did not explain most of the gap.

A bounded experiment ran one second of silent audio through Faster Whisper on
CUDA before reporting `whisper_ready`, with separate load and warm-up telemetry
and fail-safe behavior if warm-up failed. It passed an expanded 183-test focused
set. Hardware results did not support keeping it: warm-up cost 0.443s on one
restart and 1.895s on the next, but the first real transcription still took
1.937s at 1.602 RTF. The same session's second real transcription took 0.433s at
0.292 RTF. TTS and Ollama load after the early warm-up, and there is currently no
coordinated final warm point after all GPU models are resident. This ordering is
a plausible explanation, not a proven cause.

The ineffective warm-up and its extra startup cost were removed. The expanded
focused regression set passes 182/182 after removal. Any future attempt should
coordinate model preloading and warm Whisper last, then prove a first-turn
improvement on hardware before being retained. The accepted grounded happy
reply remained one sentence and the owner again reported that it sounded good.
Formal hardware smoke and full acceptance remain pending.

## 2026-09-11 — clear emotional self-reports bypass turn planning

A live reply to `I'm doing great` spent the full 5.017s planner timeout before
falling back to neutral. The response text was positive, but Vess's persistent
face and voice mood remained neutral. The downstream response generation took
only about 0.644s after the timeout, so the planner caused both most of the
avoidable language delay and the visibly incorrect mood.

Complete, unambiguous first-person emotional self-reports now select a bounded
local mood before response generation. The vocabulary covers clear happy, sad,
annoyed, and curious statements. Negated statements, mixed statements, and
utterances containing additional intent remain on the normal planner path;
explicit and contextual commands still run first. Accepted local decisions
record `turn_plan_skipped` with reason `clear_emotional_self_report` and expose
0.0ms planning time. The established focused conversation, command, memory,
interruption, and delivery regression set passes 178/178.

The owner's live retry accepted the intended path. `I'm doing great` skipped
planning, changed the persistent mood from neutral to happy, and generated a
playful first clause. Playback began 8.789s after speech ended, compared with
12.166s in the preceding matching trace, a 3.377s reduction in this one
before/after observation. This is not a controlled benchmark: transcription
varied upward from 0.773s to 2.912s while first TTS synthesis varied downward
from 5.730s to 3.984s. The generated second sentence, `I hope your day is as
sunny as your smile`, is also evidence that canned conversational phrasing
still needs attention. Subjective face and voice acceptance was not reported.

Clear emotional self-reports now also request exactly one grounded sentence,
with no simile, pep talk, or automatic question. Delivery independently stops
after the first complete sentence if the model ignores that instruction. The
owner's restarted retry said only `Good to hear!`, selected a thoughtful
performance over the happy persistent mood, and was subjectively accepted as
sounding really good. Playback began 5.014s after speech ended; transcription
took 1.569s, response generation took 1.594s, and first TTS synthesis took
1.378s. This is one additional live observation rather than a controlled
benchmark, but it confirms the intended one-sentence behavior and removes the
previously observed canned second sentence. The focused regression set remains
178/178.

## 2026-09-11 — explicit short answers receive a spoken-word budget

The accepted interruption retry answered correctly, but its approximately
116-character first clause still took 3.483s to synthesize. The TTS worker wait
was 0.1ms, so queuing was not the cause in that turn. Inspection of the locally
installed Chatterbox Turbo implementation confirmed that its public generation
path returns a complete waveform and exposes no incremental audio stream. The
smallest low-risk change is therefore to reduce only replies for which the user
explicitly requests a short answer, without changing the selected voice or
splitting ordinary sentences at new boundaries.

Those requests now ask the local model for exactly one sentence of at most 12
spoken words. The existing delivery limit still stops after the first complete
sentence. Focused language, clause, audio, interruption, and freshness coverage
passes 77/77. Three text-only probes against the loaded local model each obeyed
the constraint with the same ten-word factual answer.

The owner's matched live retry produced an eight-word, 55-character answer.
First TTS synthesis fell from 3.483s to 2.660s and speech-end-to-playback fell
from 6.513s to 4.633s. This is one matched before/after observation rather than
a general benchmark. The answer remained accurate and the old generation was
cancelled cleanly; subjective voice naturalness was not reported.

That trace also showed 1.101s spent in turn planning for the modifier-only
follow-up `stop, give me the short answer`. Vess now skips planning only when
the latest delivered turn is interrupted and the new request contains nothing
beyond a recognized brevity follow-up. Explicit and contextual commands still
run first, unresolved appearance requests still fail closed, and a standalone
short factual question still uses normal planning. The retained current mood is
recorded with `turn_plan_skipped`, while `turn_plan_ms` reports 0.0ms. Focused
conversation, command, memory, interruption, and delivery coverage passes
177/177.

The matched retry confirmed `turn_plan_skipped` and 0.0ms planning, but did not
show an end-to-end improvement over the immediately preceding run. First-clause
generation varied upward from 1.324s to 1.944s, TTS varied from 2.660s to
3.432s, and speech-end-to-playback was 6.126s instead of 4.633s. The latter is
still slightly below the original 6.513s sample, but these noisy observations
do not isolate a speedup from the planner bypass. The structural 1.101s planner
call is absent; broader latency benefit remains unclaimed.

The same trace exposed a separate false-interruption cleanup fault. Vess paused
the replacement answer, timed the candidate out after about two seconds, and
resumed playback, but the audio loop's `barge_in_capture_active` flag remained
true after the generation drained. Once the coordinator has ended its listening
state, the audio loop now clears that stale capture, resets its
assembler and detector, and publishes the cleared debug value on the next
microphone block. A deterministic regression reproduces the stuck state before
the change and passes afterward. The focused regression set passes 178/178;
live cleanup confirmation remains pending.

## 2026-09-11 — preserve speech during barge-in transcription

The final concise-answer retry exposed an audio handoff loss rather than a
language-model failure. The owner said “stop, give me the short answer.” Vess
correctly captured and committed `stop`, but while Whisper transcribed that
first fragment the microphone loop marked every new audio block ignored. It
therefore discarded the middle of the continued phrase and later delivered
only `your answer` to conversation generation. The requested brevity rule could
not activate from that incomplete transcript.

Normal utterance assembly now continues while a committed barge-in fragment is
being transcribed. Because playback is already paused during this decision,
continued microphone speech can be buffered safely and queued behind the first
fragment on the existing newest-only transcription queue. A deterministic
regression holds the first transcription open, speaks a second utterance during
that window, and proves the second transcript is dispatched as the active
conversation follow-up. Focused audio, coordinator, interruption, freshness,
LLM, command, memory, and Wikipedia verification passes 173/173.

The restarted live retry accepted the handoff. A deliberate pause split the
spoken correction into a committed barge-in transcript of `stop` followed
2.078s later by the complete follow-up `give me the short answer`. The temporary
response to `stop` entered synthesis but was skipped as stale before playback.
The follow-up retained the interrupted sky explanation as context and produced
one concise sentence with no appearance-command confusion. Transcription took
582.8ms, first-clause generation took 1.988s, first TTS synthesis took 3.483s,
and playback began 6.513s after speech ended. This is one accepted hardware
observation rather than a general performance baseline. Formal hardware smoke
and full acceptance remain pending.

## 2026-09-10 — interruption corrections stay conversational and concise

The owner's live timing pass exposed two independent failures after interrupting
a factual answer with “Actually, stop. Give me the short version.” The ordinary
sky question contained the word `blue`; appearance correction routing treated
that color word alone as recent eye-setting context and returned the appearance
clarification failure twice. Appearance context now requires an explicit
appearance term, a real control verb paired with a color, or Vess's explicit
appearance clarification. Ordinary conversation about a color no longer enters
the appearance command path, while garbled eye-color clarification remains
supported.

The restarted retry confirmed that barge-in cancelled the original generation
and the request reached conversational generation without an appearance error.
The local model still ignored both “short version” and the global two-sentence
limit, speaking three sentences. Short-response wording now adds an explicit
one-sentence generation constraint, and the streamed delivery path independently
stops after the first complete sentence. This preserves any comma-split speech
clauses inside that sentence and closes the upstream response stream when it
stops early.

The first post-fix live retry exposed one bounded vocabulary gap: Whisper heard
“stop, give me the short answer,” while the detector recognized `short version`
but not `short answer`. Barge-in and conversational routing were correct, but
the constraint stayed off and the model produced one long sentence split into
two speech clauses. The observed phrase is now an exact tested synonym. Focused
command, LLM, voice-freshness, interruption, memory, and Wikipedia verification
passes 140/140. A final live retry after restart is pending.

Durable `turn_latency` rows are now confirmed in the restarted runtime. In the
first post-fix retry, transcription took 305.6ms, speech-end to transcript took
773.4ms, first-clause generation took 3.236s, first TTS synthesis took 8.995s,
and playback began 13.010s after speech ended. These are one-run diagnostics,
not a performance baseline. Formal hardware smoke and full acceptance remain
pending.

## 2026-09-10 — chained Wikipedia corrections stay source-bound

The owner's live Wikipedia retry exposed a second correction failure. Whisper
first captured “Ada, Ada lovely,” then “out of lovely,” then “aida, lovely,” and
finally the clearly spelled `A-D-A`. Wikipedia faithfully returned Ada Wong and
Lovelyz for the first two malformed queries. The interrupted third correction
was stored, but the fourth utterance had lost Wikipedia context and entered
ordinary chat, which invented an Adventure Time character instead of rerunning
the source tool. This was a Vess context-routing fault rather than an owner
pronunciation problem.

Wikipedia context now survives up to four recent correction-only or interrupted
turns. A spelled single-word correction is compared with the latest multiword
correction and replaces only its closest word; the recorded sequence therefore
resolves to the bounded query `ada lovel*`. Any ordinary intervening turn still
ends the context. Regression coverage reproduces the full observed chain and
proves that it reruns Wikipedia without invoking either turn planning or free-
form chat. Focused Wikipedia, command, memory, interruption, freshness, and LLM
verification passes 137/137. The clean voice correction below confirms this
behavior, but no performance improvement is claimed. Formal hardware smoke and
full acceptance remain pending.

The first live retry proved that the tool path and immediate correction work:
`No I meant Ada, lovely` produced `Ada lovel*` and returned Ada Lovelace from
Wikipedia in 297.0ms. Continuing the deliberately broken sequence exposed one
remaining parser error. Whisper captured `No, I'm Aida, lovely`; punctuation
normalization split “I'm” into `i m`, and the spelling combiner retained it as
the search word `im`. The later spelled correction therefore queried
`im ada lovel*` and selected an unrelated result. Correction parsing now strips
both split and unsplit forms of that conversational prefix. The exact live
transcript is in the regression fixture and the focused set still passes
137/137. The unrelated answer took 17.476s to synthesize and began playback
18.615s after speech ended, which is failure evidence rather than a performance
baseline.

The clean live retry accepted the final behavior. After the intermediate
`Aida` lookup returned the opera, Whisper captured the spelled correction and
Vess generated exactly `ada lovel*`. The request remained source-bound, skipped
turn planning and free-form chat, and returned the Ada Lovelace Wikipedia URL
in 368.2ms. End-to-end response time was still poor: transcription took 6.297s,
TTS synthesis took 5.108s, and playback began 12.241s after speech ended. These
are measurements from this one accepted correctness retry, not a performance
baseline or evidence of a speed improvement.

The timing trace also exposed unnecessary shared-GPU work. Every delivered
utterance, including Wikipedia commands and corrections, was queued for
background durable-fact extraction. The final correction began about two
seconds after the preceding tool reply finished, inside the extractor's
possible five-second Ollama window. That overlap is a code-and-timestamp-based
inference rather than proof that it caused the entire 6.297s transcription.
Background extraction now starts only for plausible lasting first-person
statements. Questions, tool requests, corrections, temporary feelings, and
sensitive phrases skip it; explicit memory commands keep their existing path.
Focused verification passes 137/137.

The restarted live comparison supports the contention diagnosis. On the same
hardware workflow, final-correction transcription fell from 6.297s to 381.7ms,
speech-end-to-transcript fell from 6.761s to 845.5ms, and speech-end-to-playback
fell from 12.241s to 5.497s. Wikipedia returned the correct Ada Lovelace source
in 305.1ms and TTS synthesized the answer in 4.344s. This is one observed
before/after pair rather than a general benchmark, and other applications or
GPU conditions were not controlled. The first unprefixed correction in this
run arrived about 31.5s after playback drained, just beyond the configured 30s
follow-up window, and was therefore correctly wake-rejected; the wake-prefixed
retry succeeded.

Latency evidence now persists beyond the browser's 20-event diagnostic window.
The first physically started clause of each current generation appends one
`turn_latency` record containing endpoint, transcription, first-clause, TTS
worker wait, first synthesis, first audio, and speech-end-to-playback timings.
It also records whether microphone timing is authoritative and names the
pre-delivery callback marker; it stores no additional transcript text. Later
clauses and stale generations cannot publish duplicate or misleading rows.
Focused latency, audio, tool, memory, and interruption verification passes
99/99, and the established focused regression set passes 137/137. Live event
confirmation is recorded in the newer update above.

## 2026-09-09 — first bounded conversational knowledge tool

The closed command registry now includes a read-only `lookup_wikipedia` tool.
Explicit requests such as “search Wikipedia for Ada Lovelace” bypass turn
planning, while the existing planner may select the same validated tool during
conversation. The provider uses Wikipedia's fixed HTTPS REST search endpoint,
requires no new dependency or account, accepts at most 200 query characters,
reads at most 256KB, and times out within four seconds. Spoken output uses the
returned short description and identifies Wikipedia; persistent event evidence
keeps the exact query, result title, source URL, outcome, and duration.

Network execution runs on the existing conversation worker without holding the
generation/commit lock. A newer utterance can therefore supersede a lookup
immediately; the worker advances to that queued intent after the active request
returns or reaches its four-second timeout, and the stale result is recorded
with its evidence but never spoken. Appearance commands retain their atomic
state commit. Focused provider, validation, planner, command, interruption,
memory, voice-freshness, and LLM verification passes 133/133. A direct read-only
provider probe returned the real Ada Lovelace source successfully. Live voice
timing and behavior remain pending, so no end-to-end performance claim is made.
This is a constrained Wikipedia lookup, not general web browsing or arbitrary
URL fetching.

The owner's first voice check exposed a speech-correction gap rather than a
provider failure. Whisper transcribed “Ada Lovelace” as `AdderLoveLake`; the
tool completed in 423.1ms and faithfully recorded that Wikipedia returned Don
Lake. The follow-up “no, I meant Ada, lovely” then fell through to ordinary
conversation, which eventually inferred Ada Lovelace but did not rerun the
source-bound tool. Short corrections after an explicit Wikipedia turn now
retry the lookup directly. The final correction word becomes a bounded prefix
query, and the provider ranks at most three returned titles against the full
corrected phrase instead of trusting result position. A real probe of the exact
generated query `Ada lovel*` selected Ada Lovelace with the expected source URL.
The corrected voice flow still needs one live retry; no latency claim is made
for it yet.

## 2026-09-09 — direct memory answers bypass turn planning

Direct personal-fact questions such as “what's my favorite color?” now query
durable memory before the mood/tool planner and conversational model. An exact
fact-key topic wins over broader related memories; a clear best match answers
locally, ties ask for a more specific topic, and a missing fact receives an
honest local response. Database failures remain distinguishable from missing
facts and report memory unavailable. Direct questions are excluded from
background fact extraction because they state no new user fact.

The fast path is deliberately narrow so questions such as “what's my next
step?” remain ordinary conversation. Focused memory, prompt, command, delivery,
LLM, freshness, and interruption verification passes 119/119. Live latency
review passed on the owner's CUDA hardware. The accepted turn matched
`favorite_color`, recalled and prepared its first clause in 13.3ms without a
turn-plan call, synthesized first audio in 1.255s, and began playback 2.596s
after speech ended. The earlier comparable recall began playback in 10.756s
after exhausting a five-second planner bound, so this one warm live sample was
about 4.1x faster. These values describe one observed before/after pair rather
than a general benchmark result.

Origin was refreshed before implementation. `origin/main` has no commits absent
from local `main`, which is 72 commits ahead at this checkpoint. GitHub still
has the older stacked PRs #2–#5. Two remote histories are not graph-merged into
local main: `origin/fix/latest-intent-voice` has one patch-equivalent commit,
while `origin/fix/audio-detection` has 22 unique historical commits and overlaps
`brain/llm.py`, audio, voice, config, and tests. Nothing from those branches was
merged, rebased, pushed, or modified in this change.

## 2026-09-08 — explicit durable-memory controls implemented

Vess now handles explicit `remember`, `forget`, and `what do you remember`
requests through a deterministic local memory path before turn planning. An
explicit remember receipt is spoken only after the fact extractor returns a
validated candidate and the SQLite transaction commits. Same-key facts update
in place while preserving their original creation time and recording the new
source wording and update time. Forgetting deletes only one unambiguous relevant
fact; missing, broad, and ambiguous requests do not mutate the database.

Memory inspection reads at most five relevant or recently updated facts from
the database instead of asking the conversational model to invent an answer.
Explicit memory commands are excluded from automatic background extraction, so
the command itself cannot be remembered or extracted twice. A superseded
explicit remember may finish extraction but cannot commit after a newer
generation arrives. Fact extraction now has a separate bounded five-second
default timeout, configurable from `memory.fact_timeout_seconds` and clamped to
1–15 seconds, instead of inheriting the general 60-second request timeout.

Committed background and explicit stores, recalls, forgets, refusals, and
errors now appear in local debug evidence with affected keys and counts.
Durable facts retain their original user source text plus creation/update
timestamps for later reference work. Focused memory, prompt, command, delivery,
LLM, freshness, and interruption verification passes 115/115. The installed
runtime test fixture was also updated to accept the already-existing voice
style resolver argument. Ollama was not listening during this implementation
session, so live speech review remains pending; no latency or hardware result is
claimed. The protected config, voice corpus, owner WAVs, and both stashes remain
unchanged. Formal hardware smoke and full acceptance remain pending.

The first live memory review exposed one correctness gap after this commit:
Vess deleted the durable favorite-color fact and honestly said it had forgotten
it, but an immediate follow-up reconstructed “blue” from the still-visible
short-term conversation. Forget now removes recent in-memory turns containing
the forgotten fact's stored source wording or value before completing the
command. The append-only operator event log remains evidence and is never used
as conversational recall. A focused regression reproduces the exact
forget-then-query leak and passes with the short-term turn removed. The same
live sample measured 779ms speech-to-transcript, 968ms planning, 3.862s first
TTS synthesis, and 6.904s speech-end-to-playback after the owner closed other
apps. Those values describe only that single turn and do not establish a
general performance improvement.

The next live retry showed that explicit storage still depended too heavily on
the fact-extraction model. One attempt reached the five-second bound and
reported `durable_memory_error`; the exact retry returned no candidate in
410ms and correctly refused to claim storage. A later read-only probe of the
same phrase returned `favorite_color=blue`, confirming nondeterministic
extraction rather than a database failure. Common explicit forms such as “my
favorite color is blue” and “my dog's name is Rex” now parse locally into
stable keys and bypass Ollama. Other clearly durable first-person statements
fall back to a stable local note when model extraction fails, while sensitive
source text, tasks, requests, and temporary feelings remain rejected.

The owner's clean live retry accepted the deterministic path. Vess confirmed
the explicit favorite-color memory, the following question recorded
`durable_memory_recalled` for `favorite_color`, and Vess answered blue. The
local remember receipt synthesized in 1.048s. Recall was correct but slow: an
unnecessary turn-planner call exhausted its 5.006s bound before neutral
fallback, the first response clause was ready after 7.602s, TTS took 2.341s,
and playback began 10.756s after speech ended. These are single-turn live
measurements. The next latency improvement should bypass turn planning for
direct memory questions; no such optimization is included or claimed here.

## 2026-09-08 — live BF16 rejected; planner and stale-TTS waits bounded

The owner rejected the persistent-BF16 standard-Chatterbox candidate during
integrated live review because it was materially slower and the conversation
could not be completed. The isolated six-sample probe had averaged 3.503s
against 3.913s FP32 and reduced TTS-only allocation by about 1GiB, but that
result did not survive the real shared-GPU workload. The BF16 option and its
tests were reverted; the temporary preview wrapper is back on FP32.

The rejected run exposed the larger failure. One reply synthesized for 13.552s.
The next ordinary request, "how's your day?", then spent 60.002s in the turn
planner before timing out. Its failure reply waited 93.077s in the serial TTS
worker behind obsolete synthesis, took another 12.197s to synthesize, and
started playback 166.910s after speech ended. The intended follow-up arrived
after the conversation window had expired and was wake-rejected. During
shutdown the camera detector also reported an OpenCV allocation failure for an
11.5MB frame buffer. These are single-run failure measurements, not general
latency statistics.

The planner now uses a voice-specific five-second HTTP ceiling instead of the
general 60-second LLM timeout. If planning fails for ordinary conversation,
Vess records turn_plan_fallback and proceeds with a neutral normal response.
An unresolved appearance request still fails closed through
command_not_executed, so planner failure cannot restore false claims that a
tool ran. Standard Chatterbox now also checks generation freshness before every
CFM diffusion estimator step, in addition to its token-generation and decoder
stage checks. Obsolete synthesis can therefore release the GPU during the
ten-step decoder rather than holding the new planner and serial TTS queue until
the full stage completes.

Focused planner, command, LLM, delivery, interruption, freshness, cancellation,
and TTS coverage passes 119/119. The owner's fresh integrated FP32 retry then
completed the exact barge-in scenario and was judged "a lil slow but a whole
lot better" and usable. The interrupt transcript committed, cancelled the
audible generation, and discarded its obsolete prepared clause. The replacement
turn remained conversationally active: speech-to-transcript took 866.0ms,
planning completed in 1.752s, the first LLM clause was ready at 2.079s, the TTS
worker wait was 0.1ms, standard Chatterbox synthesized the first clause in
4.620s, and playback began 7.567s after speech ended. These are measurements
for this accepted retry only. Standard-Chatterbox synthesis is now the largest
observed warm-turn cost, and no broader latency improvement is claimed.

The protected config and voice corpus remain unchanged. Formal hardware smoke
and full acceptance remain pending.

## 2026-09-07 — appearance commands can complete silently

The accepted live retry still synthesized “Hex 40E0D0.” for 4.907s after the
owner explicitly said “stop talking.” Appearance commands now recognize that
silence modifier, commit the validated state change immediately, drain the
generation without enqueueing TTS, and record `silent_command_completed` for
operator evidence. The exact live compound sentence also resolves locally from
a fresh conversation instead of requiring earlier appearance context. The
focused command, delivery, interruption, freshness, LLM, and latency suites
pass 74/74. The owner's live check confirmed the accepted command committed and
drained silently in the same millisecond, but activation took several attempts:
two full commands lost the wake prefix during transcription, “Hey, you bet” was
rejected at edit distance 4, and “Hey, vet” was accepted at distance 2. Whisper
now receives the existing configured wake variants as decoding hotwords. This
keeps the existing wake-distance gate intact while giving transcription a hint
to retain and spell the name. The expanded focused audio, wake, command,
delivery, interruption, freshness, LLM, and latency suites pass 99/99. A live
retry then captured “hey best, stop talking and make your eye color orange,”
accepted the configured wake variant at edit distance 0, committed orange, and
completed silently on the first recorded command attempt. Speech-to-transcript
was 827.6ms and dispatch-to-commit was approximately 1.5ms for this single turn.
Unrelated room speech in the same run remained rejected by the wake gate. The
owner accepted the result. These observations establish this command path only;
formal hardware/full acceptance remains pending and no general latency
improvement is claimed.

## 2026-09-07 — live tool retry hardened after false claims and dropped barge-ins

The owner's second live preview was materially buggy. Multiple turquoise eye
requests entered free-form chat and produced claims such as “your new eye color
is all set” while no command executed and the debug state remained blue. A
committed “No orange” barge-in once selected blue, and later short corrections
were treated as chat. A long spoken correction was transcribed correctly only
after the two-second false-interruption timer had resumed Vess, so the transcript
was discarded. One affected turn took 10.684s from speech end to playback:
1.425s in planning and 7.816s synthesizing the unnecessarily long first clause.
That is evidence for this turn on this machine, not a general benchmark.

Common observed colors (`turquoise` and `neon pink`) now resolve locally to exact
hex values, skipping both planner and chat. Short exact or phonetically damaged
color corrections resolve locally only when recent dialogue establishes
appearance context; the recorded “No, Orin” maps to configured orange, while the
same phrase in unrelated conversation does nothing. The exact live transcript
“I want orange eyes, not turquoise” deterministically selects orange. Any
unresolved appearance action is now blocked from free-form chat and receives the
honest retry response, preventing another spoken success claim without a state
commit.

Barge-in capture now reports continued speech to the coordinator. The
false-interruption timer refreshes at a bounded rate while the utterance is still
growing, then yields to the existing transcription watchdog after endpointing.
Timer revisions prevent a cancelled old callback from racing the refreshed
timer and resuming playback. The expanded focused command, planner, audio,
interruption, freshness, delivery, proactive, voice, web, and Voice Lab suite
passes 153/153. The owner's fresh live retry then accepted an orange correction
and the follow-up “Actually stop talking and make your eye color turquoise
again.” The latter committed `set_color_hex #40E0D0`; routing took 0.1ms,
speech-to-transcript took 1.755s, first TTS synthesis took 4.907s, and measured
speech-end-to-playback was 6.663s. These are measurements for that single turn,
not a general benchmark. The retry also revealed that a direct command retained
the preceding turn's 11.982s `turn_plan_ms` display even though no planner ran.
Generation initialization now clears that field, and the focused latency,
command-flow, and LLM suites pass 45/45. Formal hardware smoke and full
acceptance remain pending.

## 2026-09-07 — conversational appearance tools implemented

Vess now routes ordinary user turns through one bounded `TurnPlan` that chooses
mood and at most one appearance-registry call using recent delivered
conversation. Clear local appearance commands still bypass the planner. Planned
calls are validated by the existing closed registry and checked for generation
freshness before execution; invalid, failed, or superseded plans cannot report
`command_executed` or fall through to a false conversational success claim.
Planner errors instead deliver “Sorry, I lost track of that. Try again?” through
the normal generation lifecycle. Proactive speech bypasses turn planning.

A local Qwen probe exposed nondeterminism in the contextual correction case:
the initial three runs resolved “I said turquoise” only once. The planner now
uses seed 0 at temperature 0 and explicitly treats a clarification answer as a
continuation of the pending action. Repeating the same non-mutating probe then
produced and registry-validated `set_color_hex #40E0D0` in all three runs.
Observed planner durations were 1.433s, 0.932s, and 0.932s on this machine; these
are feasibility observations, not a benchmark or general speed claim.

The owner's live preview confirmed successful turquoise and orange changes, a
joined exact-hex change, large and small pupils, and increased brightness. The
recorded dialogue also exposed two recognition errors: “No, orange” became “No,
Orin,” which missed the correction, and the first spoken hex was split across
utterances and became invalid `SF00AA`. Vess correctly refused the invalid hex.
The planner now resolves obvious phonetic argument damage only when recent tool
context expects that value; the exact recorded “No, Orin” case produced and
registry-validated `set_color orange` in three of three non-mutating local
probes. Rejected tool arguments now ask the owner to repeat the appearance and
value instead of giving a vague failure.

The focused command, planning, atomic commit, error cleanup, interruption,
freshness, memory, delivery, performance, voice, web-endpoint, proactive, and
Voice Lab suite passes 123/123. Hardware smoke and full acceptance remain
pending. A restarted live preview still needs to confirm the phonetic-correction
follow-up; interruption of a contextual plan also remains a live-review gap.

## 2026-09-07 — conversational tool loop design approved

The owner approved a first tool-system batch limited to conversational routing
through the existing appearance registry. The live failure was caused by
Whisper transcribing an eye-color request as “I want your iCloud to be torque
always,” followed by “I said turquoise.” The correction lacked a local command
verb, so it reached free-form chat; Vess promised a turquoise change without a
`command_executed` event and the rendered state remained pink.

The approved design replaces the existing mood-only classifier with one bounded
turn planner that sees recent delivered conversation and returns a mood plus at
most one proposed registry call. Clear appearance commands keep the local fast
path. Planned calls remain subject to registry validation and generation
freshness checks, and only committed execution may produce a success response.
Planner failures produce a deterministic retry response instead of falling
through to free-form chat. Web search, shell, files, and app control are outside
this batch.

The owner approved the reviewed design in
`docs/superpowers/specs/2026-09-07-conversational-tool-loop-design.md`. The
test-first execution sequence is in
`docs/superpowers/plans/2026-09-07-conversational-tool-loop.md`; implementation
has not started. A single
warm local Ollama feasibility probe used recent messages to resolve “I said
turquoise” as `set_color_hex #40E0D0` in 1.625 seconds; this is not a benchmark
or speed claim.

## 2026-09-07 — deterministic appearance commands replace unreliable chat

The owner considers the current face/voice mood match good enough for this
stage and prefers moving to command reliability. In the reported failure,
“make it even brighter” produced “How about a neon pink? It'll really pop!”
without any command-selection or command-execution event. The cause was
structural: only six named colors existed, the candidate gate required a known
color in the same utterance, pupil size had no command, and even an obvious
color instruction required a second nondeterministic LLM selection call.

The smallest command batch now resolves clear allowlisted appearance requests
locally: named eye colors plus reset, relative brighter/dimmer changes bounded
to `0.25-1.0`, and small/normal/large pupil sizes. Examples such as “change
your eye color to red,” “make it even brighter,” and “make your pupils bigger”
bypass command selection, execute through the same validating registry, and
use the normal delivered-turn lifecycle. Ambiguous command candidates retain
the existing model selector and generation-freshness checks. Command execution
publishes the applied eye color, brightness, and pupil scale in live debug
values, and pupil scale is applied by the existing animator before rendering.

Arbitrary colors are also supported without granting broader model authority.
An exact request such as “set your eye color to hex FF00AA” is parsed locally.
For a description such as “change your eye color to neon pink,” the selector
may choose `set_color_hex`, but the registry accepts only a `#RRGGBB` value and
converts that value directly to the existing RGB state. A real local Qwen
selection probe returned `#F400D4` for neon pink and passed registry validation.

The owner's first live review confirmed that named pink and repeated brightness
commands changed the rendered state. It also exposed three failure paths: a
joined Whisper form (`hexFF00AA`) missed local parsing, short descriptions such
as “make it neon pink” missed the candidate gate, and Qwen sometimes returned a
known command as a shorthand JSON key. Rejected selections then fell through to
ordinary chat, allowing Vess to claim the change in roleplay text and send
markdown asterisks into speech synthesis.

The follow-up accepts the observed joined-hex form and common descriptive color
words, normalizes only known command-key shorthand, and runs selection at zero
temperature. A command that cannot be validated now reports that it was not
applied instead of generating a conversational claim. Markdown asterisks are
removed before any clause reaches TTS. Three repeated real local Qwen probes for
“make it neon pink” normalized to the valid `#FF69B4` envelope and passed
registry validation.

Focused command parsing, validation, execution, atomic commit, error cleanup,
web endpoint, conversation, state, face, animator, and speech-clause coverage
passes 104/104. No speed result is claimed from these unit-level checks. A
fresh live owner review of descriptive and exact-hex commands remains the gate
for this follow-up; pupil-size review also remains pending.

## 2026-09-07 — interrupted annoyed delivery now matches its face

The owner's focused annoyed-voice review preferred dry-reference variants C
and D. The current common reference (A) was too enthusiastic, while B was
natural enough for other situations but did not sound mad. D's isolated sigh
helped communicate annoyance, though its transition into speech was too fast.

Commit `41ba54c` therefore gives annoyed standard-Chatterbox delivery its own
dry reference at `exaggeration=0.75` and `cfg_weight=0.30`. A slowed isolated
sigh plus a 240ms pause is used only on the first clause after a committed
barge-in that the mood classifier marks annoyed; ordinary annoyed replies and
later clauses do not sigh. Debug telemetry now records the resolved reference,
prelude, exaggeration, and CFG values. Startup sequencing was also changed so
Whisper readiness is explicitly awaited before the background TTS
acknowledgement prewarm. A failed load or 120-second readiness timeout skips
the prewarm instead of starting another GPU load.

Focused voice, coordinator, LLM, interruption, factory, audio, Voice Lab, and
startup-order tests pass 165/165. A real RTX 3070 integrated smoke completed
against code `41ba54c` and exercised the intended path: generation 2 was
cancelled for `barge_in`, two stale clauses were skipped, the mood changed from
curious to annoyed, and replacement generation 4 used
`assets/voice/vess-annoyed-reference.wav` at `0.75/0.30`. Only its first clause
used `assets/voice/vess-annoyed-sigh.wav`; generation 4 reached playback and
drained. Evidence is in:

`artifacts/voice-lab/standard-candidate-smoke/20260907T171237Z-70b8089d33fe4931bf917b36b1af1516/`

The run completed without an error or out-of-memory event and cleanup completed.
Whole-GPU use peaked at 7981/8192MiB, leaving 211MiB measured headroom, then
settled to 319MiB after process exit. The interrupted replacement reached first
playback in 8.606s: 0.405s transcription, 0.875s to the first LLM clause, and
7.425s for the first annoyed synthesis including its first alternate-reference
conditioning. Aggregate synthesized RTF was 1.191; render p95 was 0.820ms with
no recorded missed deadlines. The cold direct trial was much slower at 124.834s
to first playback, including 79.301s to the first LLM clause and 45.158s for
first synthesis, so this run does not support a startup-speed improvement claim.

The annoyed reference and sigh have now passed technical integration, cleanup,
and interruption checks. Their live sound and slower sigh timing still require
one short owner review. The 211MiB GPU margin remains too small for robust
acceptance, and full hardware acceptance remains pending.

A subsequent real `main.py` preview verified the startup barrier. Whisper
reported ready after 4.582s; only then did the standard-Chatterbox prewarm run,
reporting `tts_prepared` 25.379s later with no TTS error. This is a single-run
sequencing check, not a general startup benchmark, but it avoids the earlier
invalid concurrent-load condition that produced a 62.697s Whisper load. A
post-fix focused run passed 167 audio, voice, interruption, and Voice Lab tests;
the two `main.py` readiness-order tests also passed separately.

## 2026-09-07 — standard Chatterbox candidate passes bounded integrated smoke

Commit `c84acb2` adds a lazy standard-Chatterbox engine behind the existing
TTS interface, packages the 8.72-second accepted common reference with hash
`D99F481CD9608A015960B4CA49910914D34A8045AF1AD5411CFDE372F8E09B1F`, and
adds mood-specific standard controls derived from the owner's blind review.
Sad remains capped at neutral delivery (`0.5/0.5`); the rejected universal
`1.0/0.3` theatrical setting is not used. The existing Turbo sampling controls
and face definitions are unchanged. Cancellation checks cover transformer and
decoder boundaries and restore temporary hooks after each synthesis.

The focused voice, interruption, factory, style, audio, and Voice Lab suite
passes 113/113 tests. A broader selected run passed 118/119; the one failure is
the pre-existing protected local `config.json` barge-in value differing from a
repository assertion. The config was not changed to satisfy that test.

A real two-trial RTX 3070 smoke completed using an in-memory candidate override,
so production `config.json` was never edited. Both the normal and interrupted
trials completed, no error event occurred, the primary interrupted generation
was paused and cancelled for `barge_in`, stale queued speech was skipped, and
replacement generation 4 reached playback and drain. The evidence is in:

`artifacts/voice-lab/standard-candidate-smoke/20260907T162950Z-9a55aba609a048468af04e0fec710f44/`

This is a technical fit with material limits, not an acceptance result. Peak
whole-GPU use was 7977/8192MiB, leaving only 215MiB measured headroom. GPU use
returned to 329MiB after process exit and Ollama reported no loaded model. The
cold direct path took 109.515s to first playback: 51.997s to the first LLM
clause and 55.665s for the first TTS synthesis including cold model load. In the
subsequent interruption trial, transcription took 0.377s, first LLM clause
0.523s, first TTS synthesis 2.679s, and replacement first playback 8.201s after
submission. That trial's aggregate synthesized RTF was 1.356. Render p95 was
under 0.9ms with no recorded missed deadlines.

The candidate therefore warrants a short owner live voice/face review, but the
215MiB GPU margin is too small to declare robust acceptance or switch production
configuration. Full hardware acceptance remains pending. If the voice quality
is clearly better, the next engineering target is reducing cold-start cost and
GPU residency before activation. Cross-turn emotional accumulation remains
deferred until fixed mood profiles are audibly reliable.

## 2026-09-07 — consistent-voice blind review decoded

The owner completed the 16-sample blind review. The answer key shows that
standard Chatterbox is a viable expressive candidate, but a shared linear
`more exaggeration = more emotion` policy is contradicted by the listening
evidence:

- Annoyed A (standard expressive, `0.7/0.3`) and D (standard neutral,
  `0.5/0.5`) were natural and preferred; B (standard theatrical, `1.0/0.3`)
  was the clear worst. Turbo C was similar but slightly less enthusiastic.
- Curious A/B (standard `0.5/0.5` and `0.7/0.3`) were natural. Turbo C was
  faster and more excited. Standard theatrical D had useful emphasis but
  needed naturalness tuning.
- Happy B (Turbo) sounded most natural, while standard expressive C had the
  preferred calm enthusiasm/personality. Standard theatrical D was also liked
  but needed slightly less exaggeration; standard neutral A sounded more
  synthetic.
- Sad D (standard neutral, `0.5/0.5`) sounded saddest and had the most
  personality. Standard expressive B had more empathy. Turbo C sounded
  disappointed but paused too long. Standard theatrical A sounded robotic and
  was rejected.

The evidence supports mood-specific bounded controls: roughly `0.5-0.7`
exaggeration for annoyed and curious, `0.7` with a possible sub-`1.0` strong
level for happy, and `0.5` for sad with wording/performance carrying the
emotion. Standard `1.0/0.3` should not be a general theatrical level. The
samples within several groups still sounded similar, so three reliably audible
levels are not yet proven.

No production engine change has been made. The smallest candidate batch is a
standard-Chatterbox adapter with the common accepted reference voice and
mood-specific bounded controls, followed by cancellation tests and an
integrated RTX 3070 smoke using a preview config. Production `config.json`
should remain untouched until that candidate passes GPU/latency/interruption
checks and one short owner live review.

## 2026-09-07 — engine comparison repeated with one consistent voice

The owner found the first blind comparison unusable because it alternated
between the engines' unrelated built-in speakers; standard Chatterbox sounded
like an unwanted British male voice. That artifact remains valid for isolated
performance feasibility but is superseded for subjective review.

The replacement comparison conditions both engines on the same 8.72-second
reference assembled from prior Turbo audition samples 15, 29, and 48, all of
which the owner had rated natural or desirable. Three clips fit cleanly under
the model's ten-second conditioning window; sample 49 was omitted rather than
cutting it mid-sentence. The reference and every source hash are recorded in:

`artifacts/voice-lab/engine-comparisons/20260907T050748Z-3433429f66094e48b1561d2f638e1093/`

The replacement contains 16/16 valid WAVs, four randomized samples for each of
happy, sad, annoyed, and curious. All blind names are unique and every WAV frame
count/sample rate matches its answer-key record. Both isolated workers returned
zero, no failure artifact or error/traceback line exists, the workers exited,
and GPU memory returned to ordinary desktop use. Code identity is `a7788f8`;
the protected config hash remains
`E9B016B0A8E9ACD9F1CCB39BDBA721DDBD371D3F4423D665F8B45C2B96ADB55D`.

With common reference conditioning, warm synthesis measured 3.420s median for
standard Chatterbox (3.142-3.749s) and 1.710s median for Turbo
(1.525-2.320s). Maximum TTS-only CUDA allocation/reservation was 3455/3634MiB
for standard and 3077/3202MiB for Turbo. These are single comparison-run
observations. No quality winner, production speed improvement, integrated GPU
fit, or interruption result is claimed. Owner blind review of the replacement
`REVIEW.md` is the next gate; the earlier built-in-voice review should be
discarded.

## 2026-09-06 — standard Chatterbox feasibility passed; blind review pending

An isolated TTS-only probe established that standard Chatterbox can load and
synthesize on the RTX 3070. Its first uncached run downloaded the model and is
not a startup benchmark. A second cached, separate-process comparison produced
16/16 valid WAVs: current Turbo for happy, sad, annoyed, and curious, plus
standard Chatterbox at neutral (`exaggeration=0.5`, `cfg_weight=0.5`), expressive
(`0.7`, `0.3`), and theatrical (`1.0`, `0.3`) levels. Each standard level used
the same text and seed within a mood. The blind artifact is:

`artifacts/voice-lab/engine-comparisons/20260907T041812Z-26c061bd22f7429b8faac4b68d7c7f6a/`

All answer-key records have unique blind sample names and matching WAV frame
counts/sample rates. Both engine workers returned zero, no failure artifact or
error/traceback line exists, the workers exited, and GPU use returned to 485MiB.
The comparison used code `dfb176c` and the protected config hash
`E9B016B0A8E9ACD9F1CCB39BDBA721DDBD371D3F4423D665F8B45C2B96ADB55D`.
That config has no reference audio, so both engines used their own built-in
voices; this audition compares the actual live Turbo baseline with a candidate
engine, not identical speaker conditioning.

Cached process start through the first `Ready.` synthesis was about 19.9s for
standard Chatterbox and 54.7s for Turbo in these isolated workers. Warm sample
synthesis was 2.508s median for standard (2.283-3.082s) and 1.600s median for
Turbo (1.294-1.990s). Maximum TTS-only CUDA allocation/reservation was
3199/3302MiB for standard and 2853/2994MiB for Turbo. These are single-run local
observations, not production speed improvements. The earlier integrated Turbo
acceptance peaked at 7979/8192MiB dedicated VRAM, so standard's larger isolated
footprint creates a material full-stack fit risk; an integrated smoke is
required before any production switch.

No emotional-quality winner is claimed until the owner completes `REVIEW.md`.
Interruption behavior is also intentionally pending: standard Chatterbox has no
Vess adapter yet. If a standard level clearly wins the blind review, the next
bounded step is a cancellable adapter plus integrated cold/warm and interruption
smoke. If it does not win, standard Chatterbox should be rejected without
adding production complexity.

## 2026-09-06 — Chinese speech drift blocked; Turbo emotion approach rejected

The latest live debug proves that the unexpected Chinese originated in Qwen's
generated reply rather than in speech synthesis. Generation 2 produced the
mixed clause `Share the喜悦吧！`; generation 3 produced a fully Chinese response,
and those exact strings then appeared in `tts_started`. Vess now explicitly
prompts for English-only replies. A runtime boundary also rejects any generated
clause containing CJK characters before it reaches delivery memory or TTS. A
rejected first clause becomes the neutral recovery `Sorry, that came out
wrong.`; a rejected later clause is dropped after already-valid English speech.
The rejection is recorded as `non_english_clause_rejected` without copying the
bad text into the event.

The same log confirms that the current-turn mood-ordering fix is working: sad,
happy, and annoyed classifications were committed before their corresponding
replies. It also confirms that the expressive voice result remains inadequate.
The emotionally loaded live clauses were tagged `neutral`, and Chatterbox Turbo
received the intended mood sampling values but did not produce an audible mood
change for the owner. Installed Turbo source treats `exaggeration`, `cfg_weight`,
and `min_p` as unsupported; changing temperature/top-p/top-k/repetition alone is
therefore not a dependable emotion system. Faces were accepted and remain
unchanged.

Verification: the exact fully Chinese and mixed English/Chinese regressions
failed before the guard and pass afterward. All 68 focused LLM, freshness,
interruption, proactive, voice-style, voice, and expressive-TTS tests pass. The
full suite and hardware models were not run. The next voice experiment should
be a small blind A/B between the current Turbo baseline and an engine/reference
path with explicit expressive control. It must measure emotional separation,
warm/cold synthesis latency, interruption behavior, and peak VRAM on the RTX
3070 before any production engine change or performance claim.

## 2026-09-06 — current-turn voice mood lag fixed; owner retest pending

The owner accepted the live face designs but reported that the voice did not
sound noticeably sad or otherwise emotional. The session database shows that
`I had a rough day` was correctly classified as `sad`; the failure was ordering.
The reply had already been generated and queued using the previous neutral mood
before classification ran. The following sky question therefore inherited sad,
and the stop reply inherited curious. Its debug record confirms the curious
Turbo sampling values (`temperature=0.92`, `top_p=0.98`) despite a neutral stop
response.

Conversation mood classification now runs before prompt construction and speech
queueing, so the current utterance reaches both current response wording and the
immutable TTS style snapshot. A classifier result from an obsolete generation
cannot commit after a newer request arrives. Classification errors are recorded
as `mood_classification_error` and fall back to an ordinary reply rather than
silencing Vess. The reproducing regression failed against the old order and
passes with the change; 65 focused LLM, freshness, interruption, proactive,
voice-style, voice, and expressive-TTS tests pass.

This corrects the demonstrated one-turn lag but does not yet prove audible
emotional separation. Installed Chatterbox Turbo ignores `exaggeration`,
`cfg_weight`, and `min_p`; its available live controls are sampling values,
reference conditioning, and supported nonverbal tags. If the corrected combined
mood and sentence-performance profile remains too subtle, the next controlled
experiment should compare an engine or conditioned references with explicit
emotion control and measure latency/VRAM on the target GPU. No visual change is
needed from this feedback.

## 2026-09-06 — owner expressive audition completed

The blind audition artifact
`artifacts/voice-lab/auditions/20260907T022236Z-ba79c6b3898b4b80add55532ff698ab8/`
completed with 56/56 successful WAV records and 5/5 successful dialogue
records. All opaque sample IDs match the answer key and WAV set, every WAV
header matches its recorded sample count and rate, all 14 profiles have four
samples, and each text comparison uses one matched seed. There is no failure or
interruption marker. Warm sample synthesis measured 1.341s p50 and 1.828s p95
with a 0.441 p50 realtime factor after a 34.915s warmup. This single audition
does not establish a speed improvement.

Owner listening found useful natural and theatrical candidates, especially
neutral, curious-mood, happy-mood, thoughtful, and selected playful/amused
takes. The same profile varied materially by sentence, so no acoustic parameter
was changed from one take. Appended chuckles and sighs were the clearest
context-sensitive failure: a soft chuckle worked in one supportive line but a
chuckle after a greeting and a sigh after pushback sounded misplaced. The
dialogue evidence also produced a shallow, decorative factual answer while the
reserved-marker parser safely stripped extra trailing metadata.

The stable prompt now tells the model that speech events play after their
sentence and forbids them for greetings, consolation, and disagreement. It also
requires factual answers to state the accurate cause or mechanism before using
imagery. Two focused regressions failed before the change and passed afterward;
46 hardware-free LLM, performance, voice-style, and expressive-TTS tests pass.
The next owner check is a short live branch conversation covering a greeting,
consolation, factual explanation, and one interruption. Visual code did not
change in this tuning pass.

## 2026-09-06 — expressive voice candidate ready for owner audition

The isolated `codex/expressive-voice` branch now applies bounded Chatterbox
Turbo sampling profiles from persistent mood and sentence performance, while
preserving an immutable style snapshot at the speech queue boundary. Commit
`19974ef` adds the resolver and engine contract. Commit `cd6528b` adds validated
optional speech events, removes the automatic playful chuckle, and tightens the
stable prompt against canned enthusiasm, restatement, and routine closing
questions. Commit `094b58d` adds the blind Voice Lab audition with matched
seeds, rotated profile order, opaque WAV IDs, a separately written answer key,
raw and cleaned dialogue evidence, exclusive output paths, and retained failure
or interruption markers.

The initial profiles are deliberately noticeable and await owner listening.
No hardware audition, new smoke/full acceptance run, naturalness improvement,
or latency improvement is claimed. The prior accepted hardware baseline remains
the current quantitative reference.

Verification: 162 selected hardware-free style, prompt, voice, cancellation,
interruption, Voice Lab, production-session, supervisor, and child-lifecycle
tests passed in 4.595 seconds. `git diff --check` passed. The full suite and all
hardware models were not run. The owner audition must use branch code with the
protected local config supplied read-only:

```powershell
cd C:\Users\sawye\OneDrive\Documents\ChatGPT\vess\benchmark-hardening
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" tools\voice_lab.py audition --takes 1 --schedule-seed 20260906 --config C:\Users\sawye\Vess\config.json
```

Protected identities remain unchanged: `config.json`
`E9B016B0A8E9ACD9F1CCB39BDBA721DDBD371D3F4423D665F8B45C2B96ADB55D`,
manifest `AFBEBA692F09919C05F7238234DDA96074B685A8B743A432F13E4EC20985E65A`,
wake WAV `EF0855C028F6752186B4E0BA6F34FC7872A3E2CE7194EF58DDC7CA7B8B19955B`,
and stop WAV `E1F2812BAF0C67E0CC8AC343CD14EF098C6CE23AFC5415BD7D853663060EAB49`.
Both Git stashes remain `fc1f51cd3a76d8d6a9ca31bb07e2d09c21a34a5e` and
`0e58e0eb5bd581a43b563a9b661cdb19d78fb2f3`.

## 2026-09-06 — hardware smoke and full baseline accepted

The standalone owner launcher completed both required stages against local main
`4bed5369a3d087ad4f86e7fe3e3ed3d7a0bab75b` with the registered input identity.
The hardware smoke artifact
`artifacts/voice-lab/baseline/20260906T220004Z-e1074b9db4714bf7a3afb1f2cd82416e/`
is valid with 4/4 completed trials, zero failures, complete cleanup, and no
`failure.json`. The full artifact
`artifacts/voice-lab/baseline/20260906T220340Z-fe7df0143e264725a1ad0d264cb9f4e1/`
is valid with 35/35 completed trials, zero failures, complete cleanup, and no
`failure.json`. All six full-run worker PIDs are absent and the baseline lock is
absent. Every owned worker has host resource samples; worker stderr contains no
error, exception, traceback, or cuDNN-symbol failure lines.

Full-run warm latency (30 trials) was 403.2/494.0ms p50/p95 transcription,
546.3/709.9ms first LLM clause, 2.302/3.417s first TTS synthesis, and
3.334/4.429s to the first silent-player call. Cold latency (5 independently
started workers) was 352.8/565.2ms transcription, 6.615/12.116s first LLM
clause, 34.392/51.626s first TTS synthesis, and 41.488/58.598s to the first
silent-player call. This identifies cold TTS initialization as the largest
measured startup delay; it is evidence for prioritization, not proof that a
particular optimization will improve it.

All five interruption trials recorded the primary generation pausing and being
cancelled for barge-in, followed by replacement-generation playback and drain.
The harness uses a silent-player call as its playback boundary, so physical
speaker stop latency remains outside this evidence. Rendering reported three
missed deadlines across the 35 trials; the p95 of per-trial render p95 was
0.926ms. Idle-gate p95 was 4.88% CPU, 2% GPU, and 223MiB dedicated VRAM. During
the workload, GPU p95 was 96% and dedicated VRAM peaked at 7979MiB of the
reported 8192MiB. This run establishes a baseline only; no comparative speedup
or winning configuration is claimed.

Hardware smoke and full acceptance are complete. The remaining owner acceptance
item is one ordinary live microphone/speaker/face check: wake Vess, hear speech,
interrupt it once, and confirm the face remains responsive. The full test suite
was not rerun. Owner config, manifest, WAVs, and both Git stashes remain
preserved.

## 2026-09-06 — Windows CUDA worker crash fixed; acceptance still pending

The integrated worker diagnostic exposed a separate native-library failure from
the earlier Ollama response-header timeout. With the ordinary production import
order, the worker exited while Chatterbox initialized and its stderr contained
`Could not load symbol cudnnGetLibConfig. Error code 127`. The installed
CTranslate2 4.8.1 package bundles a single cuDNN 9.10.2.21 core DLL, while
PyTorch 2.6.0+cu124 supplies the complete cuDNN 9.1.0.70 library set. A controlled
comparison completed when PyTorch initialized its libraries before
faster-whisper/CTranslate2.

`perception/audio.py` now performs that initialization on Windows only when the
configured Whisper device is CUDA and the configured voice engine uses PyTorch
(`kokoro` or `chatterbox_turbo`). CPU Whisper and non-Windows paths keep their
previous import behavior. After the change, the normal Voice Lab worker—not a
special wrapper—completed transcription, Ollama generation, Chatterbox synthesis,
and silent playback, then unloaded the configured Ollama model with complete
cleanup. Diagnostic evidence is outside acceptance artifacts at
`C:\Users\sawye\OneDrive\Documents\ChatGPT\vess\cold-load-diagnostics\20260906T141221Z-graph-461a924f\`.

That diagnostic ran with Codex open and without the idle gate, so its timings are
observations rather than acceptance measurements: 364.6ms transcription,
15.213s to the first LLM clause, 39.297s first TTS synthesis, 54.879s to the first
silent-player call, and 66.945s total model pipeline. They do not establish a
performance improvement. In particular, this proves the native worker crash is
fixed but does not prove the earlier 60-second Ollama response-header timeout is
fixed.

The diagnostic also showed that a worker crash could be obscured by a secondary
close-pipe error. The supervisor now keeps the primary worker failure kind, phase,
and message, appends any cleanup error, and still marks cleanup failed. A cleanup
failure after otherwise successful work remains a `cleanup_failure`, preserving
the strict close-acknowledgement contract.

Verification: 70 focused audio, worker-session, supervisor, and child-lifecycle
tests passed; the new evidence-preservation regression was observed failing before
the supervisor fix. No full test suite or hardware acceptance was run. The owner
config, corpus manifest, WAVs, and both Git stashes were not modified. The CUDA
initialization fix begins at `1ee2a2e`; this session also adds the supervisor
evidence fix. Hardware smoke/full acceptance
and the ordinary live microphone, speaker, interruption, and face checks remain
pending.

## 2026-09-06 — isolated Qwen cold-load diagnostic completed

Diagnostic evidence (outside acceptance artifacts):
`C:\Users\sawye\OneDrive\Documents\ChatGPT\vess\cold-load-diagnostics\20260906T135316Z-05fb90fd/`.
An owned Ollama 0.33.3 server on a temporary loopback port loaded qwen2.5:7b
and returned one token (`OK`) in 25.203 seconds. The API reported 13.030s load
and 12.139s prompt evaluation for 33 tokens. The server log confirms 29/29
layers offloaded to the RTX 3070. This was a short non-streaming diagnostic,
with a 180s timeout, Codex open, and no Whisper/TTS loaded by the probe; it is
not a live-pipeline benchmark or acceptance result. No persistent settings changed.

The probe does not reproduce a universal cold-start hang. It does not explain
why the integrated attempt timed out: prompt and co-resident models differ.
Next controlled comparison should isolate those differences before changing
runtime timeout or model placement defaults.

Taskkill initially reported a child termination error. Subsequent read-only
verification found all three recorded owned PIDs absent and neither temporary
port listening; `cleanup-verification.json` preserves that follow-up without
rewriting the original summary. The pre-existing server remained available
with no model loaded. No hardware acceptance run or test suite was rerun.
## 2026-09-06 — repeat smoke times out before Ollama response headers

Owner attempt `artifacts/voice-lab/baseline/20260906T134435Z-c8ac338000dc486aadc35e0ea66abba8/`
ran code `39de457`. Cold-01 failed with `Ollama response headers: TimeoutError:
timed out`; zero completed trials, full not started. Transcription took
1841.1ms and wake acceptance succeeded. The conversation error arrived 60.009s
after llm_started. Cleanup reports complete and the baseline lock is absent.

The rotated `%LOCALAPPDATA%\Ollama\server-1.log` now exposes the previous
September 5 attempt: Qwen reached model warmup, then the client disconnected
before llama-server finished loading, yielding HTTP 499 after one minute.
This supports investigating cold model initialization; it is not a matching
server trace for today's attempt. No runtime settings changed or benchmarks
rerun. Next useful diagnostic is an isolated cold-load run with retained
server output and a bounded observation window, not another unchanged full
acceptance attempt. Hardware acceptance remains pending.
## 2026-09-05 — timeout reporting fixed; Ollama cause still unconfirmed

The failed owner's trace contains no command-selection event, so the timeout
occurred on the spoken-response path. Existing evidence does not distinguish
waiting for response headers from reading the response stream; no placement,
model, or timeout default was changed on that basis.

Ollama stream errors now identify the headers/stream boundary and exception
type. Conversation errors carry their generation ID. Benchmark telemetry waits
fail promptly on errors from the current generation, ignoring stale-generation
errors, and preserve the reason and raw events. Already-failed worker results
no longer acquire misleading missing-success-metric errors during validation.

65 focused LLM, session, result-validation, and supervisor tests passed; diff
whitespace checks passed. No hardware rerun or full test suite was run. The
underlying cold Ollama timeout is not claimed fixed. Next owner smoke, using
the existing standalone launcher with Codex closed, can provide the missing
network-stage evidence. Existing acceptance artifacts remain untouched.

## 2026-09-05 — owner hardware smoke rejected; full not started

Reviewed owner-run attempt:
`artifacts/voice-lab/baseline/20260905T234932Z-638fd16658674c2b8dac17b784f40c60/`
against code `9334d8d86161aff413c3aea0e3d384c19f1d9e0f`.

- Smoke `valid=false`: cold-01 failed, zero completed trials. No warm trials
  or full attempt ran. The launcher correctly stopped after the failed smoke.
- Idle gate passed. Recorded owner audio transcribed in 1997.2ms and the wake
  phrase was accepted. `llm_started` was followed by `conversation_error`
  (`timed out`) 60.016 seconds later, matching the 60-second HTTP timeout in
  `brain/llm.py`. No silent-player call was recorded; the trial subsequently
  failed waiting for that boundary.
- Returned raw events are retained in `results.jsonl`; the empty metrics
  object and resulting missing-metric messages are not independent measured
  failures of every pipeline stage. No response/audio latency is available.
- Summary reports cleanup complete; the baseline lock is absent and the
  recorded worker PID was not running at review time.
- During the LLM wait, sampled dedicated VRAM peaked at 6144MiB and shared GPU
  memory at about 511MiB. These host samples do not establish the timeout's
  cause. Ollama's available server log contains no corresponding diagnostic.
- Rendering continued (2495 render tick events); one 179ms missed frame was
  recorded. This is not proof of uninterrupted 30fps or live visual acceptance.

No benchmarks were rerun and no runtime settings or existing evidence changed.
Next investigation: identify why the cold Ollama request timed out and make
terminal conversation failures surface promptly in the benchmark. Hardware
smoke/full and the ordinary live mic/speaker/face checks remain pending.

## 2026-09-05 — integration and visual feedback

The benchmark hardening commit `435565e` was fast-forwarded into local `main`.
Updated target-machine dry-run passed with valid evidence and complete cleanup:
`artifacts/voice-lab/baseline/20260905T233505Z-97f448b7cccc4733874be97c4792e9dd/`.
This attempt predates the visual changes below; it contains no inference trials.

The visual update adds a subtle thinking pulse (at most 8% dimming, 2.4-second
cycle, eased entry/release) in the existing animator. Listening retains priority,
and state brightness, mood colours, eye geometry, and voice settings are preserved.
The web preview has a responsive layout, activity labels derived from the existing
runtime flags, collapsed diagnostics, bounded network requests, failed-control
feedback, and visible disconnect/recovery states. Hidden tabs skip new polling.
The browser's labels are status feedback, not measurements of audio onset.

Verification: 51 focused animator/face/web/behavior tests passed. Browser checks
covered thinking/listening labels, successful and failed colour reset, preview
disconnect/recovery, unavailable status, and a 375px viewport without horizontal
overflow. The production renderer's conversational-cycle simulation passed
geometry and determinism checks with zero invalid frames. An animated review is
saved outside this repository at
`C:\Users\sawye\OneDrive\Documents\ChatGPT\vess\visual-review-20260905\preview.gif`.
Subjective visual acceptance remains with the owner; no speedup is claimed.

A standalone owner launcher is available at
`C:\Users\sawye\OneDrive\Documents\ChatGPT\vess\Run Vess acceptance.cmd`.
It refuses to start while Codex is running, then runs one smoke and proceeds to
full only after successful evidence validation. Its Codex guard was checked.
Close Codex, Vess, and other GPU-active applications before running it. It does
not close other applications or retry rejected attempts. Hardware smoke/full
and the live microphone/speaker/face check remain pending.

## 2026-09-05 — approved benchmark hardening batch

Implemented on `codex/benchmark-hardening`, based on local main at `0cdadef`.
Originally verified in the separate `benchmark-hardening` worktree, then
merged into local main in the integration session above. Nothing was pushed.

1. **Input identity:** environment evidence and worker readiness include
   config, manifest, schedule, and individual WAV SHA-256 hashes. Each WAV
   decode verifies the same bytes it decodes against the session's pinned
   identity. Parent/worker mismatches reject the attempt. The new corpus hash
   includes audio bytes; earlier metadata-only corpus hashes are not directly
   comparable with new attempts.
2. **Worker ownership:** readiness failures and interruptions reap owned
   workers; stderr goes to exclusive attempt-local diagnostic files. Shutdown
   requires a closed acknowledgement and exit code zero. Forced shutdown and
   unreaped startup workers cannot produce successful cleanup evidence. Final
   cleanup unloads the configured model after trial work has begun and leaves
   a pre-existing Ollama server running.
3. **Evidence acceptance:** returned worker payloads and lifecycle events are
   fsynced to `results.jsonl` before validation, including returned failures.
   Parent checks trial identity, finite required metrics, raw timing pairs,
   and matching generation lifecycle evidence. Summaries separate phases and
   categories while retaining the explicitly labeled aggregate. Successful
   attempts require valid host resource rows for each child PID and phase.

**Verification:** 114 focused hardware-free unittest tests passed on
2026-09-05. Coverage includes corpus/session identity, real lightweight child
processes, supervisor, evidence, runtime, adapters, CLI, and ordinary and
interrupted production voice graphs with fake models. The full test suite was
not rerun. Local diff review completed; the attempted independent reviewer
was unavailable because its usage limit was reached.

**Preservation:** SHA-256 hashes of the owner's config, manifest, and both WAVs
match the pre-change snapshot. Both stash commit IDs and original main HEAD
are unchanged. No existing attempt artifacts were edited.

**Limits and next checks:** resource coverage is a minimum per-child check,
not proof of gap-free per-trial sampling or fresh GPU readings. Worker events
that never reach the parent before a hard kill cannot be recovered from the
result journal. Hardware smoke, full acceptance, and live microphone/speaker/
face checks remain pending. This batch does not change visuals, animation,
voice tone, or inference settings; no visual review is needed for it and no
latency or reasoning improvement is claimed.

## Automated Voice Lab baseline — implementation complete, hardware acceptance pending

The repeatable baseline harness is implemented and merged into local `main`.
It validates and hashes a fixed
owner corpus, captures immutable environment/resource evidence, runs the real
production voice graph through a silent player, supervises cold and warm child
processes, and exposes `record`, `baseline --dry-run`, `baseline --smoke`, and
the full baseline command. It never edits `config.json`, closes unrelated
applications, or treats silent-player publication as physical DAC onset.

### Acceptance ledger

- [x] Automated unit verification: **389/389 passed** against the repository
  default config on 2026-09-05.
- [x] Compile verification: `python -m compileall -q brain voice_lab tools
  perception output` exited 0 on 2026-09-05; `git diff --check` was also clean.
- [x] The untracked local `manifest.json` and both owner WAVs were recorded and
  preserved outside Git.
- [x] Target-machine dry-run passed with `summary.json` `valid=true`, cleanup
  complete, and no `failure.json`:
  `artifacts/voice-lab/baseline/20260903T232855Z-030fac5d21664bae818f1c025ca284ec/`.
- [ ] Pass hardware smoke with exactly 1 completed cold and 3 completed warm
  trials, no missing metrics, and complete cleanup. Artifact path: not created
  yet. Two attempted runs were rejected by the idle gate and are not accepted
  evidence.
- [ ] Pass the full baseline with exactly 5 completed cold and 30 completed
  warm trials, `summary.json` `valid=true`, no `failure.json`, and complete
  cleanup. Artifact path: not created yet.
- [ ] Perform one ordinary live Vess check: configured microphone wakes Vess,
  speaker output is audible, one interruption pauses/replaces speech, and the
  face remains responsive. Pass/fail and timestamp: not run.

No latency winner or optimized setting is claimed. Hardware work remains
unchecked until those exact attempts are run in order and their artifact paths
are recorded here. Run the hardware smoke and full baseline standalone with
Codex and other GPU-active desktop applications closed. Resource sampling now
polls `nvidia-smi` at most once per second so the harness does not create
artificial CPU load during the idle gate.

## Step 7 done — conservative unprompted triggers, live-camera gated

Vess can now initiate one short line on its own after a meaningful presence or
interaction transition, without pretending that trigger context was something
the user said. The runtime remains deliberately dormant with the repository's
current static image source: only `camera.source == "camera"` constructs the
proactive trigger worker. Static `image` and `video` sources never enable real
unprompted speech.

### Change

`brain/triggers.py` owns pure trigger decisions plus a small 0.5-second polling
worker. The first two triggers are `returned_after_absence`, which requires an
actually observed `present -> absent -> present` cycle lasting at least four
hours, and `quiet_interaction`, which requires 30 minutes without a real user
interaction while a person is visibly present. Startup while already absent
cannot manufacture a long absence.

Both triggers share hard gates: no unprompted line while muted, listening,
thinking, speaking, absent, or inside the configured 22:00-08:00 quiet hours;
one accepted proactive line per 60 minutes; and no second proactive line in the
same idle/presence stretch until the user genuinely interacts or a new absence
cycle begins. Failed proactive submission races do not consume the cooldown or
one-shot latch.

`State.last_interaction` is updated only by real user submissions. Vess's own
proactive output does not advance that clock, preventing a self-sustaining nag
loop where one unsolicited line eventually becomes justification for another.

`brain/proactive.py` adds a focused `ProactiveConversationWorker` on top of the
existing conversation pipeline. Trigger context is labeled as a proactive
system observation, not a user request. Proactive generations reuse the same
latest-generation cancellation, clause splitting, physical delivery ledger,
TTS, and short-term delivery truth as normal speech, but skip command selection
and mood classification from trigger context. Delivered proactive speech is
remembered as assistant-only short-term context; it never enters durable fact
extraction because there is no user text. A later ordinary prompt also omits an
empty `User:` label for that assistant-only turn.

`main.py` now defaults to the proactive-aware conversation worker, starts the
trigger worker only for the live `camera` source, and shuts triggers down before
the audio/conversation/voice pipeline. With the current `camera.source =
"image"`, startup prints that proactive speech is off because a live camera is
required and no trigger thread is created.

This pass does not invent active-window, typing, call-state, acoustic-silence,
or probabilistic heuristics. Those need trustworthy producers before they can be
hard gates rather than guesses dressed as context.

### Verification

The trigger worker was built tests-first. Tests-only commit
`84ad278e6a2b34a449101dcafb8a6a7adb379336` produced Actions run **187**:
**282 tests** ran, the existing **281** passed, and only the missing
`TriggerWorker` import failed. Production head
`39a04ec03cd558021e2576dd0ce354100d006072` then passed run **188**, including
behavior verification and comprehensive eye validation.

Runtime-gating tests-only commit `5cc447d4e73e86dfa049fa8817b4b407f6a97420`
produced run **189**, failing only the expected missing live-camera builder,
proactive runtime default, trigger shutdown ownership, and 0.5-second polling
contract. Production runtime commit `aef3f49e0da4a513cb7d03b3f1efaa5ac5e4b827`
passed run **191** completely.

Final review restored one written provenance requirement that the first green
implementation had relaxed. Commit `288ef573a658ea6cf4f5d6cae94d23eb8a6105d4`
added a regression requiring assistant-only proactive history to omit a blank
`User:` label; run **192** ran **291 tests** and failed only that regression.
Commit `fa8ccb83ca85c4f5023202c69d82b463c45e2a77` changed exactly one conditional
in `brain/llm.py`; run **193** then passed **291/291 unit tests**, behavior
verification, comprehensive eye validation, artifact upload, and the failure
gate.

A base-to-head review from Step 6 main
`f5b7206fdb21952dac9e12c613836b48fe1c3470` found changes only in the trigger
and proactive-conversation modules, one prompt-history conditional, one config
value, one State field, runtime wiring, Step 7 design/plan docs, and their tests.
No shell/control authority, filesystem actions, desktop-perception stub,
probabilistic scoring, or acoustic-silence trigger was introduced.

### Next hardware check

The code path is complete, but presence-driven behavior is not claimed as
physically validated without a webcam. When one is available, switch
`camera.source` to `"camera"`, keep the intended camera index, restart Vess, and
verify real `present -> absent -> present` transitions plus mirror direction in
the installed position. Until then, the static `test.jpg` path continues to
exercise vision without ever enabling unprompted speech.

## Step 6 done — closed command registry

Vess now has one closed, reusable command boundary shared by voice and the local
web API. This pass deliberately ships only `set_color`; the model can select an
action, but it never owns execution authority and cannot invent shell commands,
paths, code, arbitrary RGB values, or future commands that do not have a real
handler.

### Change

`brain/commands.py` owns the executable catalog, strict JSON-shape validation,
human-authored color palette, and final execution. `OllamaClient.select_command`
receives only that live catalog and returns untrusted JSON or `null`. The
`ConversationWorker` runs the selector only after a cheap Python candidate gate,
then revalidates the result through the registry before any mutation. Ordinary
conversation goes directly through the existing chat path with no extra selector
call.

The candidate gate is intentionally narrow rather than vocabulary-based. Direct
requests such as `turn blue`, `please change your color to blue`, and `Could you
make yourself red?` are eligible. Conversational questions such as `why does the
sky turn blue?` and `Can you explain why lights turn red?` are not, preventing a
hidden Ollama latency tax on normal speech.

Voice and web receive the exact same `CommandRegistry` instance. `GET /commands`
exposes only the executable catalog; `POST /commands` goes through the same
validator/executor as voice. Unknown commands, unknown values, malformed shapes,
and extra fields fail closed. The older local `/color` operator endpoint remains
separate from model authority.

Generation safety is enforced at the state-commit boundary. A stale model
selection cannot execute, and the final generation check plus the current
`set_color` mutation are atomic under the conversation request lock. That lock
is acceptable only because the current handler is a tiny in-memory commit;
future slow OS actions must use a prepare/commit split rather than holding it
around slow work. Executor failures are logged as `command_error`, finish and
drain the generation, and do not silently fall through to ordinary chat or
create a fake delivered-memory turn.

### Verification

The feature was built tests-first. Run **150** failed only because the registry
did not exist; run **152** passed after the closed palette/executor landed. Run
**153** failed only on the missing strict Ollama selector; run **154** passed
after selection was added. Run **155** then exposed the missing generation-safe
conversation wiring.

Final review added three more deliberate regressions rather than trusting the
first green implementation. Run **160** failed only because an executor error
did not drain its generation; run **161** passed after cleanup was added. Run
**162** failed only because a newer request could supersede a generation during
the tiny command commit window; run **163** passed after the freshness check and
commit became atomic. Run **164** failed only because `why does the sky turn
blue?` incorrectly entered the command-selector path; run **165** passed after
the candidate gate was tightened to front-loaded imperative/polite-command
shape.

Run **165** completed successfully on production head
`ea547555ec765736c68b62254bbc700462ba886a`: the unit-test job, behavior
verification, comprehensive eye validation, artifact upload, and failure gate
all passed. The suite contains **263 tests** at this checkpoint.

No unrestricted `subprocess`, shell, filesystem-path, code-evaluation, or raw
model-to-executor path was introduced.

### Next

Continue with the next numbered task in `PLAN.md` from a fresh branch after this
exact documentation head is verified and Step 6 is fast-forwarded into `main`.

## Expressive TTS — conservative Chatterbox first pass

The sentence-level `PerformanceCue(expression, intensity)` already reached both
the face and the selected TTS engine, but Chatterbox Turbo ignored it and sent
only the raw clause text to `model.generate()`. This pass makes spoken delivery
consume that existing cue without inventing a second emotion classifier.

### Change

The live Chatterbox mapping is deliberately narrow. A non-empty clause tagged
`playful` at intensity **0.60 or higher** receives one trailing `[chuckle]` token
before Turbo synthesis. Neutral delivery, low-intensity playful delivery,
unknown labels, and every other current performance label keep the original text
unchanged. Normal and cancellable synthesis use the same preparation function,
so stale-generation preemption cannot silently produce a different speaking
style.

This is intentionally not a general `mood -> sound effect` table. Turbo clearly
supports paralinguistic tokens such as `[chuckle]`, but the broader tokenizer
also contains style-looking tokens whose practical behavior is less clearly
specified. Those remain Voice Lab experiments until real A/B listening shows
that they improve this voice. In particular, `sympathetic -> [sigh]` and
`curious -> [gasp]` are not being added merely because the tokens exist.

`tools/voice_lab.py tts` now accepts `--expression` and `--intensity`, forwards
one explicit `PerformanceCue` through the existing benchmark, and writes each
variant to its own directory such as
`artifacts/voice-lab/tts/chatterbox_turbo/playful-0.65/`. Neutral and expressive
runs therefore cannot overwrite each other's WAVs or JSON results.

### Verification

Tests were written before production code. The tests-only head
`100dae479ecca67fa5efd0b30449eda114c3cb2a` produced Actions run **125**. The
existing suite remained green while the new expressive adapter, benchmark, and
Voice Lab expectations failed because cue-driven text preparation and benchmark
arguments did not exist yet.

Production commits `df73ea0a5a0636e410b3202bcdceac6bc7456c9b`,
`7857fcd8bd882d4e887e095106b5dc3174e7bc93`, and
`566313d3ff056b2c2ec4597f3f9037337513fc30` implemented the adapter and lab
plumbing. Run **128** then exposed one older structural test whose expected call
still encoded the pre-expressive contract (`second` rather than
`second [chuckle]`). The runtime behavior and every new regression were already
green, so commit `5af44ab804853a53c2892976ac907c9baea5f230` updated only that stale contract.
Run **129** passed unit tests, behavior verification, and comprehensive eye
validation.

A final tests-first check noticed that neutral and expressive Voice Lab runs
would otherwise overwrite the same output directory. Commit
`f8d07c45f13f1030674b67f9ff027d10a4469da2` added that failing artifact-path
expectation; Actions run **130** failed only that one test. Commit
`ce8955eaec61b7741adc413e014d1d4d4157850a` separated results by
`expression-intensity`; run **131** then passed unit tests, behavior verification,
and comprehensive eye validation.

A base-to-head review from the completed Voice Lab head
`c60c6ba064d80c4a104ef12295380a5735900fe5` found changes only in the Chatterbox
adapter, Voice Lab/TTS benchmark plumbing, and expressive tests. No LLM prompt,
endpointing, queue policy, playback lifecycle, face behavior, or `config.json`
changed.

### Next real-machine check

Generate matching neutral and playful benchmark WAVs on the real Chatterbox
runtime and listen blind enough to answer the question CI cannot: does the
chuckle actually make Vess feel more alive, or merely make every playful line
sound performative? The current mapping is intentionally easy to remove or
narrow if repeated playful clauses make the effect annoying. Do not expand to
more expressive tokens until that A/B evidence exists.

## Voice Lab — repeatable local voice benchmarks

The manual voice-latency workflow had become its own bottleneck: each experiment
required pulling code, editing config, restarting Vess, recreating speech timing
by hand, and pasting `/debug`. Several stale-TTS checks then exercised different
queue states simply because a human could not reliably hit a
few-hundred-millisecond synthesis window. Voice Lab makes the objective parts of
those experiments deterministic and repeatable instead.

### Change

`voice_lab/` now provides reusable local benchmark logic:

- a strict manifest plus mono 16 kHz PCM16 WAV corpus loader
- offline endpoint replay through the production `UtteranceAssembler`
- Whisper word-error-rate, transcription-latency, and realtime-factor metrics
- cancellable-TTS `release_ms_after_cancel` timing
- one `tools/voice_lab.py` CLI with `endpoint`, `whisper`, `tts`, and `cancel`
  subcommands

Settings sweeps deep-copy configuration and never mutate `config.json`.
`tools/benchmark_tts.py` remains the low-level synthesis benchmark and now
accepts a caller-selected output directory plus optional `PerformanceCue`
metadata. Voice Lab results live under ignored `artifacts/voice-lab/`.

`voice_corpus/` documents an owner-first corpus and includes a manifest example.
WAV/MP3 files remain ignored. Public-dataset clips are local benchmark inputs,
not repository content; their `source` stays explicit so owner speech and public
speech are not collapsed into one misleading score.

`PLAN.md` now explicitly schedules voice work as **Voice Lab -> expressive TTS
-> endpoint/Whisper/TTS optimization**. Expressive TTS must consume the same
per-clause `PerformanceCue(expression, intensity)` already driving the face,
not a second emotion classifier.

### Verification

Tests were written before implementation. Tests-only commit
`c82b26bf6572c9dd5e42b15333ccd075ede5eda7` produced GitHub Actions run **113**:
**209 tests** ran, and only the five new Voice Lab modules failed to import;
the existing **204** tests stayed green.

Implementation commit `7e6c6e1695d12dcaad970d5efefd5baaef3f8778`
added the corpus, endpoint, Whisper, cancellation, and CLI paths. Actions run
**114** passed the unit-test job, behavior verification, and comprehensive eye
validation. A later direct-launch regression deliberately executed
`python tools/voice_lab.py --help` from the repository root. Commit
`ff13011a3f1708e8c7fbc7f3ffb9567cbf6f49d5` exposed the missing repo-root import
bootstrap in run **118**, whose only failure was that new test with
`ModuleNotFoundError: performance`. Commit
`9039a0b3dbcdd7b9f7f74dbf2697a1d86ce855d7` applied the same root-bootstrap
pattern already used by the other repository tools; run **121** then passed the
unit-test job, behavior verification, and comprehensive eye validation.

A production diff review found Voice Lab isolated to the new developer package,
`tools/voice_lab.py`, and a backward-compatible extension of
`tools/benchmark_tts.py`. No live audio loop, LLM, State, playback, or
`config.json` behavior changed.

### Next real-machine use

Pull the feature branch and build the initial **15-25 owner-WAV corpus** using
normal speech rather than benchmark-announcer delivery. Copy/edit
`voice_corpus/manifest.example.json`, then use Voice Lab to compare endpoint
thresholds and Whisper beam variants against identical recordings. The real
Chatterbox `cancel` and `tts` commands then measure the RTX 3070 directly. CI
intentionally does not load Whisper or Chatterbox, so those hardware numbers
remain a local measurement rather than a simulated claim.

## Stale TTS preemption — cancel obsolete Chatterbox generation

Real-PC rapid-follow-up telemetry exposed a concrete head-of-line delay: a new
response measured **700.6 ms** of `tts_worker_wait_ms` while an obsolete
Chatterbox generation was still synthesizing. The current generation's own
first synthesis then took **627.6 ms**. Debug events showed generation 6 being
skipped only `after_synthesis`/`queued`, proving that generation invalidation
could discard stale results but could not stop the synchronous Chatterbox
`generate(text)` already occupying the single synthesis worker.

The same microphone experiment also rejected `audio.silence_seconds = 0.30`
for normal use: a natural hesitation was finalized before the speaker could get
the intended thought out. The repository remains at **0.45**; do not treat the
~150 ms endpoint reduction from 0.30 as a free latency win.

### Change

`VoiceOutput` now passes a generation-staleness callback only to TTS engines
that expose an optional `synthesize_cancellable(...)` entry point. Ordinary
engines and the legacy synthesis callable retain their existing blocking
contract, so their worker-wait telemetry remains truthful.

`ChatterboxTurboEngine` implements that optional path without loading a second
model or running concurrent GPU synthesis. It checks cancellation before work,
at each safe transformer forward boundary during Turbo speech-token generation,
before the S3Gen flow/vocoder stages, and once more after generation. A
`SynthesisCancelled` exception unwinds obsolete work back to the existing
serial worker. `VoiceOutput` records this as `stale_tts_skipped` with stage
`during_synthesis`; cooperative cancellation is not a `voice_error`.

This is cooperative rather than magical GPU preemption. A CUDA kernel already
executing cannot be interrupted halfway through by Python. The obsolete turn
stops at the next checked Python/module boundary, so the real reduction in
`tts_worker_wait_ms` still requires hardware measurement.

### Verification

Tests were written before production code. Commit
`402408f143d8c8aa366e7d3631eb2c33ab0b1f53` added two regressions: a newer
generation must start without waiting for an obsolete cancellable synthesis,
and the Chatterbox adapter must abort inside its token loop and remove its
cancellation hook. GitHub Actions run **107** ran **204 tests** and failed only
those two new expectations.

Production commit `e0e5134380b583115c5a971475d3e9eb9712247c` added the
cooperative cancellation path. GitHub Actions run **108** then ran **204/204
unit tests** successfully, followed by successful behavior verification and
comprehensive eye validation. The older regression that intentionally uses an
uncancellable/legacy synthesis call still passes, confirming worker-wait
telemetry was not weakened to manufacture a green result.

A production diff review found only `output/tts/base.py` (+4),
`output/tts/chatterbox_turbo.py` (+61/-2), and `output/voice.py` (+15/-2).
There are no config, delivery-ledger, playback, memory, or queue-policy changes,
and the physical `on_delivery` lifecycle boundary remains untouched.

### Next hardware check

Pull the feature branch, ensure local `audio.silence_seconds` is back at
**0.45**, restart Vess, and create several rapid follow-ups while an earlier
response is still being synthesized. A successful preemption should produce
`stale_tts_skipped` with `stage = "during_synthesis"` and materially reduce the
new generation's `tts_worker_wait_ms` from the measured **700.6 ms** case. Do
not assume a particular residual delay because it depends on which Chatterbox
stage or CUDA kernel was active when the generation changed.

## First-clause TTS latency pass — early balanced comma

Real-PC telemetry with `audio.silence_seconds` temporarily set to **0.30**
locally measured **320.7 ms** endpoint wait, **235.3 ms** Whisper execution,
**422.7 ms** to the first LLM clause, **106.5 ms** TTS worker wait, and
**1590.8 ms** first-clause TTS synthesis. Total last-speech to playback was
**2678.1 ms**. A later 36-character clause synthesized in **698.6 ms**, while
the inter-clause playback gap stayed at **0.5 ms**. That isolates the dominant
latency in this sample to the size of the first Chatterbox synthesis request,
not the already-pipelined later clauses.

The slow first sentence was `Imagine floating together in a starry expanse,
where our thoughts are the only light.` Its comma lands at character 45, but
the old splitter only considered comma boundaries after the buffer reached
**120 characters**. The full 85-character sentence therefore went to
Chatterbox in one synchronous `generate(text)` call. The current Chatterbox
Turbo adapter exposes whole-chunk generation rather than incremental audio, so
there is no native token-streaming switch to enable in Vess's existing path.

### Change

Only the first spoken chunk gets a lower-latency comma option. A comma between
characters **40 and 59** can become the first TTS boundary if it occurs before
strong punctuation. After the first chunk is emitted, the existing 120/180
character clause policy is unchanged. Very short introductory phrases such as
`First, then second.` remain intact, and a comma split keeps the same
sentence-level performance cue because comma is not a strong performance
boundary.

This is deliberately narrower than globally lowering the clause-size limits.
The goal is to get useful first audio moving without turning every later
sentence into a chain of tiny TTS jobs. Physical prosody still needs a real
speaker check: CI can prove which text chunks are produced, but it cannot prove
that the early comma sounds natural.

### Verification

Tests were written before production code. Commit
`5656eecb14d0b1a393246d2d60ed8c46b0f38868` added the measured slow sentence
plus a short-comma guard; GitHub Actions run **104** failed the unit-test job on
the old splitter and skipped behavior preview as expected. Production commit
`9ccf757bca9a0ed91be62bee48146745b6468e65` then implemented only the
first-chunk rule. Run **105** passed the full unit-test job, behavior
verification, and comprehensive eye validation.

A production-commit diff review found only `brain/llm.py`, with **14 additions
and 2 deletions**. No TTS engine, delivery, memory, config, or later-clause
policy changed in that commit.

The repository still keeps `audio.silence_seconds` at **0.45**. The measured
0.30 value is a local hardware experiment and should not become the repository
default until natural mid-sentence pauses are confirmed not to split.

### Next hardware check

Pull this branch, keep the local 0.30 endpoint experiment if desired, restart
Vess, and exercise several normal prompts. Compare `tts_first_synthesis_ms`,
`tts_first_audio_ms`, and `speech_end_to_playback_ms` on responses whose first
sentence contains a natural comma near the new window. Also listen for an
unnatural pause or prosody reset at that comma. Keep the heuristic only if the
real first-audio reduction is meaningful and the spoken result remains natural.

## Latency telemetry follow-up — beam 5 and TTS worker wait

Real-PC measurement on the RTX 3070 showed that Whisper `small` with CUDA and
`int8_float16` was fast enough at beam 5 and that beam 1 was not an acceptable
accuracy trade. Changing only `beam_size` from 1 to 5 corrected the measured
transcript to `Say, plants turn sunlight into energy.` in **393.1 ms** at
**0.14 RTF**. The repository and `_make_transcriber()` fallback now therefore
use **beam 5**. This commit deliberately does **not** also change the repository
`device` or `compute_type`; those remain separate variables rather than being
silently bundled into the beam decision.

The same hardware run measured a warm LLM first clause at **184.5 ms**, first
TTS synthesis at **595.2 ms**, and an approximately **470 ms** endpoint wait.
A long second TTS clause took **1908.3 ms**, but because it synthesized during
playback the audible inter-clause gap was only **69.6 ms**. Rapid follow-ups
then exposed the different problem that matters here: a stale synthesis already
executing in the serial TTS worker can hold the newer generation behind it.

### New telemetry

- `audio_blocks_dropped` is published as **0** from `AudioLoop` construction,
  instead of appearing as `null` until the first detected capture gap.
- `tts_worker_wait_ms` is generation-scoped and measures **clause enqueue to
  actual synthesis start**. That definition is intentional: it includes time a
  new clause waits in the TTS queue behind an obsolete synthesis, plus any
  one-ahead prepared-audio backpressure before the engine can start.
- `tts_first_synthesis_ms` is the engine execution time for the **first
  successfully synthesized spoken clause** of the current generation. It is
  frozen once reported, while the older `tts_synthesis_ms` remains clause-level
  playback telemetry and can therefore show a later clause.
- Both new first-clause values reset with the existing generation-scoped latency
  bundle. Delayed timing from an obsolete generation is ignored.
- Existing `stale_tts_skipped` events remain separate from these durations.
  Worker wait tells us how long the current generation was blocked; stale-skip
  events tell us whether obsolete work was involved. Synthesis time is not
  inflated to hide either condition.

Synthesis timing now has its own callback from `VoiceOutput` to
`ConversationWorker`. It is **not** a physical-delivery receipt. The first green
attempt incorrectly sent `clause_synthesized` through `on_delivery`; an existing
exact lifecycle test rejected that because delivery accounting is deliberately
limited to playback events. The implementation was corrected rather than
weakening that test. The dedicated timing callback is generation-filtered by
`ConversationWorker`, preserving the same atomic debug-bundle ownership as the
rest of the latency telemetry.

### Verification

The initial tests-only commit ran **200 tests** and failed only the four new
expectations, proving beam 5, zero-drop initialization, first-TTS telemetry, and
head-of-line worker wait were not already present. The first implementation
made the new tests pass but failed one existing physical-delivery lifecycle
test, which exposed the callback-boundary mistake above. A second tests-first
red run then failed exactly on the missing dedicated synthesis-timing API and
the still-polluted delivery sequence.

After the boundary fix, GitHub Actions run 102 passed the full **200/200 unit
tests**, `tools/render_behavior_preview.py`, and the comprehensive eye
validation. A base-to-head review from `505951f3229a7d3cc39e7bf8f78e7f01c6bbbc2e`
confirmed that the only config behavior changed in this pass is Whisper beam
1 -> 5; `audio.silence_seconds` is still **0.45**, and the repository Whisper
`device`/`compute_type` defaults are unchanged.

### Next latency experiment

Do **not** lower `audio.silence_seconds` in the telemetry commit. The next
behavioral pass should change only **0.45 -> 0.30** on the real microphone and
exercise ordinary sentences containing natural mid-sentence pauses, short
hesitations, and sentence endings. Compare endpoint wait and transcription
boundaries against the 0.45 baseline, and keep 0.30 only if it reduces endpoint
latency without creating premature utterance splits. CI can verify segmentation
mechanics, but it cannot determine whether a human pause sounds natural enough
not to be cut off.

## Generation-scoped conversational latency telemetry

The audio path now distinguishes the last sample VAD considered voiced from
the later moment when the configured silence window finalizes the utterance.
It derives the last-voiced timestamp from the captured block's monotonic
arrival time and the sample offset within that block instead of stamping
"speech ended" after endpointing has already finished.

`GET /debug` now adds these live values for accepted spoken requests:

- `latency_generation_id` — response generation owning every displayed latency
- `latency_timing_valid` — false when a capture gap makes endpoint timing unsafe
- `endpoint_wait_ms` — last voiced sample to utterance finalization
- `transcription_queue_ms` — finalization to Whisper actually starting
- `transcription_ms` — Whisper execution
- `tts_first_audio_ms` — first LLM clause ready to pre-delivery playback marker
- `speech_end_to_playback_ms` — last voiced sample to that same marker

The complete timing bundle follows the accepted request through ordinary and
barge-in paths via an explicit timed-submit interface; the original one-argument
request callback remains compatible. All public latency fields are reset and
published together for one generation. Rejected or empty transcripts therefore
cannot overwrite Whisper values while leaving LLM/TTS values from an older
accepted turn, and delayed receipts from obsolete or cancelled responses cannot
update the current bundle.

If the bounded microphone queue overflows, `audio_blocks_dropped` increments and
the active utterance's sample-derived endpoint is invalidated instead of
reporting false precision. No VAD threshold, silence duration, Whisper setting,
clause split, or interruption policy changed.

`tts_first_audio_ms` and `speech_end_to_playback_ms` currently end at the
the marker immediately before synchronous delivery/debug callbacks. They are
not player-call or DAC timestamps; `latency_playback_marker` reports
`pre_delivery_callback` to make that boundary explicit. The existing
leading-silence telemetry remains separate,
so hardware results must not claim sample-accurate physical onset from these
values. Real-PC measurement is still required before choosing an optimization.

## Voice diagnostics console added

The browser preview now includes a compact Diagnostics panel, refreshed every
0.5 seconds from `GET /debug`. It reports mic peak, VAD activity/buffered
duration, whether audio is being ignored during speech, and the existing
listening/thinking/speaking flags. It retains the latest 20 local-only worker
events: transcript and wake decision, Ollama request/first clause/completion,
Kokoro preparation/playback, and errors. This is an in-memory operator aid;
it does not query or extend the Step 5 memory database.

Live check: the console showed microphone input and Whisper transcribed
`Can you, can you help me and give me something, brother?`; it was correctly
recorded as a rejected wake because it did not begin with a configured
variant. Current idle mic peaks were about **0.008**, below the configured
VAD threshold of **0.015**, so quiet speech may need a lower threshold after
testing a deliberate “Hey Vess” request.

Follow-up: the first console build emitted literal newlines into JavaScript
string literals, which stopped both browser polling loops. The page now emits
escaped `\\n` separators; a regression test checks the served source. After
restart/reload, the in-app browser showed a live face `blob:` URL and populated
diagnostics with no new console error.

## Step 4 done — local threaded voice loop and append-only event history

Vess now runs the local path `microphone -> energy VAD -> CPU Whisper ->
fuzzy wake gate -> Ollama -> Kokoro` without moving model, audio, database,
or web work into the 30fps face loop. The microphone callback only queues
16kHz mono blocks; a background audio worker segments utterances and sets
`state.listening` only during transcription. It discards input while Vess is
speaking, so interruption handling remains intentionally out of scope.

### Voice behavior

- Wake matching normalises punctuation/case and checks the first one, two, or
  three words against configurable variants using Levenshtein distance. The
  initial variants are `hey vess`, `hey best`, `hey guess`, and `heaviest`;
  the threshold is 2 and all of it is in `config.json` for microphone tuning.
- Every rejected transcript is retained as `wake_rejected` with its raw text,
  tested prefix, closest variant, and edit distance. Accepted wakes receive
  the same metadata and dispatch only the text after the matched prefix.
- Empty accepted requests play the cached `Yeah?` acknowledgement. Other
  requests use a single local Ollama worker, stream completed clauses to a
  serial CPU Kokoro worker, and keep the face thinking until the first clause
  is queued.
- A valid classifier result changes `state.mood`, gives it that mood's decay,
  and appends a `mood_changed` record. The main loop calls
  `State.expire_mood()` each tick, which atomically makes expired state truly
  neutral and logs the reverse transition.

### Event history

`brain/memory.py` provides only the deliberately minimal, append-only
`events(timestamp, event_type, payload_json)` SQLite table. Writes have a
dedicated background owner. A session start, wake accept/reject, both mood
directions, and browser colour override set/reset are recorded. Querying,
facts, retrieval, and summarisation remain Step 5 work.

### Verification

`python -m unittest discover -s tests -v` passes **22 tests**, covering VAD
boundaries, fuzzy acceptance/rejection, queued SQLite persistence, clause
streaming, serial speech, event instrumentation, colour history, and state
expiry. `python -m compileall -q brain control output perception main.py
state.py` exits cleanly.

A bounded live `python main.py` run started the configured image detector,
opened the browser preview (real `GET /frame.png` returned HTTP 200), loaded
Kokoro, and wrote session/rejected-wake records. The production `OllamaClient`
also streamed `Vess local model ready.` from the installed local `qwen2.5:7b`
model. The exact USB microphone, a spoken accepted request, and audible
speaker playback still need a physical in-room check; the event log will show
which wake variants Whisper actually needs.

### Known limitations, intentionally deferred

- Step 4 transcribes every segmented utterance with Whisper on CPU, giving
  continuous CPU load and roughly one second of wake latency. A dedicated
  local wake-word engine such as openWakeWord is a later separate step, not an
  addition to this loop.
- There is no vision-model call at wake time: the current camera path has no
  safe shared latest-frame handoff, and another GPU model conflicts with the
  VRAM constraint. This remains an open later design task.

## Step 3 done — browser config UI with a live native preview

`control/web.py` adds the local browser target. It joins the existing
`Display` fan-out, so every 64x64 render can go to the browser, cv2, and later
the LED panel at the same time. The browser target is enabled by default;
set `display.cv2_enabled` to `true` for the existing cv2 fallback alongside
it. The web server and browser launch run in their own threads, and
`WebPreview.show()` only copies a frame under a lock — encoding and HTTP work
never enter the 30fps render loop.

### Browser UI

- `http://127.0.0.1:8080/` shows the exact 64x64 RGB output, upscaled with
  browser nearest-neighbour.
- It polls lossless `/frame.png` at **30fps**, not a reduced preview rate.
- The colour picker sends `PUT /color`; **Use mood colour** sends `DELETE
  /color` to clear the override explicitly.

`State.color` is now `None` by default, meaning use the active mood colour.
An explicit RGB tuple overrides only colour, persists through mood changes,
and uses the animator's existing 0.4s interpolation on both set and reset.
Mood eye shape, blink rate, and movement continue unchanged.

### Measured

90 real `GET /frame.png` requests at the intended 30fps cadence completed in
3.001s (**29.99fps**). The live face frame was **1,062 bytes** as PNG; mean
localhost request latency was **0.842ms**, p95 **0.988ms**, max **1.065ms**.
PNG polling has ample headroom, so no WebSocket transport is needed.

### Verification

`python -m unittest discover -s tests -v` passes all 8 tests, covering colour
override/reset, lossless frame delivery, the 30fps UI contract, local server
lifecycle, and browser-target fan-out. `python -m compileall -q control
output perception main.py state.py` also exits cleanly.

## Step 2 done — eyes track a person from a real image

`config.camera.source` is now `"image"` with `path` set to `"test.jpg"`, so
the application can exercise perception without a webcam. `test.jpg` is
Wikimedia Commons' *Example of person portrait.jpg* by Marin Bobek, used under
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

### End-to-end verification

The configured `ImageSource` loaded and mirrored the photo, then downscaled it
to **512x342**. Real CPU YOLO inference returned four `person` detections;
`pick_subject` chose the largest and `write_state` set:

| state value | result |
|-------------|--------|
| `person_present` | `true` |
| `person_pos` | `(0.3778, 0.2507)` |
| `objects` | `["person"]` |

Feeding that exact state into `FaceAnimator` produced a pupil gaze of
`(-0.244, -0.399)` and an initial whole-face lean of `(-0.032, -0.035)` px.
The face is therefore following the real selected subject through the same
state path the running detector thread uses.

### CPU benchmark

After one warm-up inference, ten calls to `Detector.detect()` at the configured
512px maximum measured **24.2–36.8 ms/frame**, **27.1 ms mean** (25.6 ms
median), or **36.92 fps**. The configured 3 fps means inference occupies about
8.1% of each 333 ms detector interval, leaving the render loop independent in
its own thread as designed.

The webcam mirror-direction check remains a later hardware follow-up, not a
blocker for this image-based completion of step 2.

## YOLO weights downloaded and load verified

`yolo11n.pt` (5,613,764 bytes) was downloaded from the Ultralytics GitHub
release and loaded successfully with `ultralytics.YOLO`. It is located at
`C:\Users\sawye\Vess\yolo11n.pt`; Ultralytics saved the relative model name in
the repository working directory, rather than in the previously expected
`C:\Users\sawye\weights` folder.

This completes only the model-download prerequisite. `Detector.detect()` has
not been run against an image or camera yet.

## Step 2 implementation — before real-model verification

`perception/camera.py` and `perception/detector.py` exist and are wired into
`main.py`. The detector runs in its own thread; the render loop never waits on
it. **Nothing here has been run against the real YOLO model or a real camera**,
so step 2 is not done.

### Historical blockers

- **No room image or webcam.** The model is ready, but `Detector.detect()`
  still needs a real frame before the detection path can be checked.
- **No webcam.** On order. `config.camera.source` is `"camera"` and there is
  nothing at index 0, so `main.py` prints `perception off: no camera at index
  0` and carries on rendering. The `t` key still injects a fake `person_pos`,
  which is why it was kept rather than replaced.

### What was built

- **`camera.py`** — `FrameSource` with three implementations: `CameraSource`
  (live, index from config), `ImageSource` (one still, returned forever) and
  `VideoSource` (looped). Which one is used is `config.camera.source`, so
  switching to the real camera when it arrives is one line of JSON.
  `Camera` wraps a source and does the two per-frame jobs — mirror, then
  downscale to `max_frame_px`.
- **`detector.py`** — `Detection`, `pick_subject`, `Detector`, `write_state`,
  `run_detection_loop`. The detector is pure: frames in, detections out, no
  clock and no state. `write_state` folds one frame into `State`.
- **`main.py`** — starts the detector thread if a source and a model can be
  had, prints why not otherwise, and joins it on the way out.
- **`config.json`** — new `camera` block (`source`, `index`, `path`, `mirror`,
  `max_frame_px`), and `detector.confidence`.

### Mirroring

`camera.mirror` defaults to `true`. It is a horizontal flip of the frame in
`Camera.read()`, not a coordinate flip further down, so exactly one thing
decides which way round the room is. Moving to your left sends the eyes to
your left, which is what a face on a wall should do.

One consequence to remember: the tier 3 vision model will be handed the
mirrored frame, so any text in the room reads backwards to it. Nothing depends
on that yet. If it matters later, the fix is exposing the unflipped frame
alongside rather than moving the flip.

### Multiple people

`pick_subject(detections)` is the only place a subject is chosen. Largest box
for now. Everything that needs a subject calls it, so swapping in speaker
identification later is one function body changing. Nothing upstream of it
collapses the candidate list — the detector reports every person it sees and
the picker decides. The rule is written into `PLAN.md` under Eye movement.

### Verified without hardware or the model

| check | result |
|-------|--------|
| `pick_subject` | chose the larger of two people, ignored a bigger chair |
| gaze point | 0.365 down the box, against a 0.575 centre — head, not navel |
| mirror | left-side block lands right when mirrored, not when off |
| downscale | 1920x1080 -> 512x288 |
| `open_camera` | refuses missing file / unknown kind / absent camera, with reasons |
| video source | loops: frame means `[0, 77, 157, 0, 77, 157, 0]` |
| absence grace | survives a dropped frame; `present_since` not restarted by a blip |
| real absence | clears `person_present`, `person_pos`, `present_since` |
| return after absence | starts a fresh `present_since` |
| detection loop | 11 frames in 0.6s at 20fps, stopped cleanly on the event |

### Two judgement calls

- **Gaze targets 22% down the person's box**, not its centre. Box centre is
  the torso and the face would appear to stare at your chest.
- **Presence has a 1.5s grace period.** One dropped detection would otherwise
  make the face look away and snap back. `present_since` survives a blip and
  only restarts after a real absence.

Both are constants in `detector.py` with the reasoning beside them.

### Detector runs on the CPU, deliberately

`torch` here is `2.13.0+cpu`, `cuda False`. That is now written into
`PLAN.md`'s hardware section as a design decision rather than an accident: the
GPU belongs to Ollama, and overflowing the 8GB drops throughput ~30x with no
graceful degradation. If the detector is ever too slow the fix is lowering
`detector.fps` or `camera.max_frame_px`, never moving it to the GPU.

## Next task

**Step 4: voice loop** — audio -> Whisper -> Ollama -> Kokoro. When the
webcam arrives, separately switch `config.camera.source` back to `"camera"`
and confirm mirror direction in its installed position.

## Mood drives movement

Runtime state still picks *where* the face goes. Mood now scales *how* it gets
there, through an optional `movement` block per entry in `moods.json` —
multipliers against the constants in `animator.py`. The constants are the
physics; the multipliers are the character. A mood with no block moves exactly
as neutral, so nothing that already existed had to change.

Keys and limits: `hold` 0.25-3.0, `spread` 0.3-1.6, `ease` 0.3-3.0, `bob`
0.0-2.0, `track_bias` 0.25-2.0, `gaze_lag` 0.0-1.0, `gaze_y_bias` -0.6-0.6,
`track_break` 0.0-0.6. Multipliers default to 1.0, lags and biases to 0.0.

### Measured, 180s idle per mood

| mood    | snaps | face x range | gaze reach | mean gaze y | settle into thinking |
|---------|-------|--------------|------------|-------------|----------------------|
| neutral | 72    | 3.38px       | 1.00       | -0.06       | 1.10s                |
| happy   | 86    | 3.40px       | 1.00       | +0.02       | 0.77s                |
| sad     | 0     | 2.71px       | 0.80       | **+0.40**   | 2.13s                |
| annoyed | 150   | 2.36px       | 0.70       | +0.03       | 0.83s                |
| curious | 124   | 4.54px       | 1.00       | +0.13       | 1.00s                |

Annoyed is tense: twice neutral's snap rate in a third less space. Curious is
the opposite — a third more snaps across a third more room. Sad records zero
snaps because it is the one mood that *eases* its pupils rather than
snapping them, which is what reluctance turned out to mean in practice.

### Tracking a person at x=0.95

| mood    | gaze x reached |
|---------|----------------|
| curious | +1.00          |
| neutral | +0.90          |
| sad     | +0.54          |

Sad lands short and breaks off to its resting point on ~7% of frames, then
looks back. It never stops knowing where the person is — `track_bias` is
clamped so it can never reach zero, because a face that ignores you reads as
broken rather than as sad.

### The two careful bits

- **Multipliers ride in the same dict as the shape and colour**, so the one
  existing easing loop interpolates them for free. Measured across a
  neutral to sad transition: `move_ease` 1.00 -> 1.48 -> 1.74 -> 1.90 over
  0.4s. Timing never snaps while the shape morphs.
- **Clamped on the way in**, at the point a mood entry is read. Because an
  eased value is a blend of two already-clamped numbers, every intermediate
  frame is in range too. Fed a deliberately hostile block (`hold` 0, `bob`
  1000, `spread` 99, `track_bias` 0, `gaze_y_bias` -12) the face still
  renders, still moves, still tracks, and stays inside its edge budget.

### Also

- The bob's phase is now accumulated rather than computed from elapsed time.
  A mood that changes the bob period would otherwise jump the sine mid-breath.
- The edge budget adapts: the eased offset is capped at `_FACE_MAX` minus
  whatever the bob is currently using, so happy breathing 1.35x harder simply
  travels less. Verified across every mood plus the hostile one.
- Fixations pushed to the full +/-1.0. Biggest single-frame snap now moves the
  left pupil 5.6px, against ~1.7px before.
- `tick()` 0.22 ms/frame, unchanged in practice.

### PLAN.md — and a correction

This clone was three commits behind `origin/main`. The remote already had a
`PLAN.md` revision carrying the asymmetric geometry **and** an `Eye movement`
section — I reported that neither existed, having checked only the local
`git log` without fetching. They did exist. Merged now, resolved toward the
remote: its Face design and Eye movement sections are the owner's own text
and say more than mine did.

My additions are folded in under `### Eye movement` as three subsections:
whole-face movement, mood changes how it moves, and a **future** note that
with several people in frame gaze should target whoever is speaking. That
note also records the `pick_subject(detections)` rule for step 2, and that
direction-of-arrival needs a mic array the hardware list does not have.

### Two rules from the merged plan the code does not yet follow

- **"Nothing moves randomly."** Idle fixation choice and every hold duration
  come from `random.Random`. The plan wants each movement traceable to
  something in `State`, and idle gaze to "drift toward the last thing that was
  interesting" — which needs the world model that does not exist yet. Blink
  irregularity is explicitly sanctioned, so that use of the RNG is fine.
- **`speaking` has no glance behaviour.** The plan asks for mostly-on-person
  with occasional looks away, because unbroken eye contact is unsettling.
  `state.speaking` is currently unread by the animator.

## Whole-face movement

The eye pair now drifts around the canvas, separately from the pupils moving
inside the eyes. Both happen at once and at different scales.

**The two motion models are deliberately different.** The face eases
(exponential, max 0.088 px/frame measured); the pupils snap (1.24 gaze-units
in a single frame). Same tick, same frames, opposite feel. That contrast is
the point — matching them would flatten it.

Written into `PLAN.md` as a new `### Movement` subsection under Rendering.
There was no section called "Eye movement" to add it to.

### What drives it

| state             | offset                          | tau  |
|-------------------|---------------------------------|------|
| thinking          | (-1.6, -2.4) — up and away      | 0.5s |
| listening         | lean 2.4px toward + 0.6 down    | 0.5s |
| tracking a person | lean 2.0px toward               | 0.5s |
| idle              | wander 6 points, hold 4-9s      | 1.4s |

Priority is top to bottom. Vertical lean is damped to 0.55 of horizontal — a
person high in frame shouldn't lift the face as far as a person at the edge
moves it sideways. With no person, `listening` settles centred rather than
leaning nowhere.

Idle holds 4-9s against the pupils' 1-3s, so the two systems never look
synchronised.

### Bob

1.0px amplitude, 5.2s period, applied *outside* the easing so it stays a
clean sine instead of something the ease is forever chasing. Runs under
every state.

### Staying off the edges

The eased offset is capped at 2.5px and the bob adds at most 1.0px, so total
travel is 3.5px in any direction — enforced by construction rather than by a
final clamp. The pair spans x 16-48 and y 23-48 at rest, so worst case still
leaves a 12px margin.

`offset` is a float and stays one. A sub-pixel shift renders as a change in
edge brightness, which is what makes a one-pixel drift look like drifting
rather than jumping.

### New keys

`k` toggles thinking, `l` toggles listening. Nothing sets either field yet, so
without them three of the four documented behaviours can't be seen. `t` still
cycles the fake `person_pos`, and tracking now leans the face *and* points the
pupils in the same frame.

### Measured

- `tick()` still 0.20 ms/frame. The movement is a handful of scalar ops.
- Idle wander over 60s: x -1.79..+1.60, y -1.40..+0.60.

## Step 1 done — eyes that blink

`python main.py` opens a window showing the 64x64 face at 8x nearest-neighbour.
It blinks irregularly, wanders its gaze, and morphs between all five eye
shapes in `moods.json`.

**The two eyes are different.** Left is 16x22 with its top-left at (16, 26);
right is 12x16 at (36, 23) — smaller in both dimensions and sitting 6px
higher. Not a mirror, not a slant flip. Every shape in `EYE_SHAPES` defines
both eyes independently and none derives one from the other, so a mood can
move them by different amounts (`curious` raises the right eye 8px above the
left, against 6px at neutral).

Built: `state.py`, `output/face.py`, `output/animator.py`, `output/display.py`,
`main.py`. 526 lines total, largest file 164.

Keys in the preview window:

- `1`-`5` — set mood (order follows `moods.json`: neutral, happy, sad,
  annoyed, curious)
- `t` — cycle a fake `person_pos` (off, left, top, right, bottom) so the
  tracking path works before `camera.py` exists
- `q` / Esc — quit

### What each piece does

- **`state.py`** — the `State` dataclass exactly as `PLAN.md` specifies, plus
  an `RLock` and a `locked()` context manager. The lock is set in
  `__post_init__` rather than declared as a field, so it stays out of the
  repr and equality.
- **`face.py`** — pure renderer. Takes a flat dict of numbers and returns a
  64x64x3 `uint8` array. Knows nothing about time or `State`.
- **`animator.py`** — owns time. Reads `State` under its lock, never writes.
- **`display.py`** — `DisplayTarget` base with `show()`; `PreviewWindow` is
  the only implementation. The websocket preview (step 3) and the LED panel
  (step 8) become more targets, not edits to this file.
- **`main.py`** — load config, build the three objects, loop at 30fps.

### Design notes

- **Eye shapes are a parameter vector, not ten drawing routines.** Every
  shape carries the same ten keys per eye (`cx`, `cy`, `w`, `h`, `radius`,
  `slant`, `arc`, `pupil`, `pupil_r`, `pupil_y`), flattened to `l_w`/`r_w` and
  so on, so a mood change is one componentwise lerp across both eyes. Colour
  rides along as `color_r`/`color_g`/`color_b` in the same dict — prefixed to
  stay clear of the right eye's `r_` keys.
- **The asymmetry is fixed.** It never drifts, is never randomised, and does
  not breathe between two states. Neutral is the same face every run; only
  mood morphs change the relationship between the eyes, and they always
  resolve back to the same baseline.
- **Easing is exponential**, tau 0.133 (~95% within the 0.4s the plan asks
  for), rather than a timed ramp. Retargeting mid-ease stays smooth instead of
  restarting.
- **Edges are antialiased.** The shapes are drawn from signed distance fields
  with a one-pixel soft edge. The panel is full RGB per pixel, so a partly lit
  edge pixel is real output, not a resolution lie — and at 16px wide it is the
  difference between a curve and a staircase. The upscale in the preview stays
  strictly nearest-neighbour.
- **The pupil is a hole**, not a bright dot: eye body in the mood colour,
  pupil punched out to black. Highest contrast on an LED panel, and it shrinks
  to nothing as the lid closes so a blink ends on a solid line.
- **Each pupil travels as far as its own eye allows** — reach is computed
  from that eye's half-width and pupil radius, so the small right pupil moves
  about 1.8px against the left's 2.8px for the same gaze value. Falls out of
  the asymmetry rather than being tuned.
- **Gaze is one code path.** Idle picks from seven fixed fixation points, snaps
  to one, holds 1-3s, snaps again. A sub-pixel drift from two sine waves with
  no common period rides on top, so the eyes are never perfectly still. When
  `person_pos` is set it simply becomes the fixation point every frame; step 2
  replaces the fake key with the detector and nothing else changes.
- **Blinks** run 0.17s, shutting faster than they open, gap 2.2-6.0s scaled by
  the mood's `blink_rate`, with an 18% chance of a double blink.

### Measured

- `animator.tick()` costs **0.20 ms** against a 33.3 ms budget. Rendering is
  not going to be what makes the face freeze; blocking calls in the loop will
  be.
- Blink irregularity over a simulated 120s: 29 blinks, gaps 0.33-6.07s.

### Learned / surprising

- `PLAN.md` does not contain the eye geometry. The only face measurements in
  it are "an eye is ~12-16px across" (line 100) and "rounded-rect eyes with
  pupils" (line 104) — no coordinates, no per-eye sizes, no mention of
  asymmetry, and `git log` shows the file untouched since the upload commit.
  The numbers above came from the owner directly. **They should go into
  `PLAN.md`**, because right now the authoritative file and the code disagree
  about whether the face is symmetric.
- `cv2.destroyWindow` raises `cv2.error: NULL window` if the window is already
  gone — which it is whenever the user closes it with the title bar rather
  than pressing `q`. Every run that ended by clicking X exited code 1.
  `PreviewWindow.close()` swallows it now.

- Shearing the whole eye box for `slant` reads as a brow angle, but the first
  values (2.5 and -3.0 px) turned a 7px-tall eye into a rotated sliver. The
  smaller right eye needs less slant than the left for the same read, which is
  why `narrow` uses 2.2 and 1.8 rather than one value.
- The happy arc is a circle subtracted from below. Its radius controls
  curvature and has to be *smaller* than the eye is wide (0.62 × w) or the arch
  comes out nearly straight.

## Open questions (new)

- **`animator.py` is 382 lines.** `CLAUDE.md` says past ~300 it is probably
  two modules, and it now holds four separate clocks: blink, mood easing,
  gaze, and face drift. The clean split is the two movement systems into
  `output/motion.py`, leaving the animator to orchestrate. That is a new
  module and therefore the owner's call, so it has not been done.
- **The detector must not assume one person.** `PLAN.md` now says the
  subject comes from `pick_subject(detections)` and that nothing upstream of
  it may collapse the candidates. Step 2 has to honour that even though the
  picker's body is one line today.

- **Pupil travel is small in real pixels.** Gaze is -1..1, but that maps to a
  reach of only 2.8px in the left eye and 1.8px in the right, so a full
  fixation swing is ~3.5px peak-to-peak and the micro-drift is ±0.2px —
  sub-pixel, visible only as edge shimmer. Correct by construction (the pupil
  must stay inside its eye) but worth deciding whether the fixation points
  should push closer to ±1.0 now that the face moves too.

- **The pair sits low and tight.** Together the eyes span x 16-48 (centred)
  but y 23-48, which is ~3px below the panel's vertical centre, and the gap
  between them is only 4px. That is what the given coordinates produce. Easy
  to nudge if it reads wrong on the panel.

- **Who owns `state.color`?** The animator currently takes colour from the
  mood entry in `moods.json`, per `PLAN.md`'s "target: from state.mood". That
  leaves `state.color` unread. Step 6's `set_color` command needs a rule for
  which wins — override until the next mood change, or mood always wins.
  Decide before writing `commands.py`.
- **`config.json` `display.width`/`height` are unread.** `face.py` has 64x64
  as constants because the plan says render natively. Either the config keys
  go, or `face.py` reads them. No urgency.
- **Mood decay is read-only.** The animator treats a mood as expired once
  `mood_until` has passed, but nothing writes `state.mood` back to `neutral`.
  Whoever sets moods in step 4 should decide whether the field gets reset.

## Verified working (environment, not code)

- Ollama + `qwen2.5:7b` — 100% GPU, 4.7GB, 4096 ctx, fast when warm
- Vision model — near-instant
- `faster-whisper` small int8 on CPU — 4.8s of audio in 2.1s
- Kokoro TTS on CPU — 0.75s cold, ~0.5s warm, `af_heart` voice

## Open questions (carried over)

- Panel mounting spot not decided (right of desk vs above). Doesn't block
  anything — camera position is independent.
- Voice choice not final. Kokoro ships several; currently `af_heart`.
