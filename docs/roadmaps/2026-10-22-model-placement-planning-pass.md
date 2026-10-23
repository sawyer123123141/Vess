# Model placement planning pass — 2026-10-22

This continues `2026-09-02-voice-runtime-performance-planning-checkpoint.md`
and answers its question 6 — how much latency comes from VRAM capacity versus
concurrent residency versus text length — with measurements rather than
interpretation.

**No placement change is made here.** One finding is solid enough to act on,
one is not, and this document is explicit about which is which.

## Live baseline

One ordinary spoken turn on 2026-10-22, generation 16, all three models
resident and warm:

| stage | ms |
|---|---|
| `endpoint_wait_ms` | 458.0 |
| `speech_to_transcript_ms` | 1233.6 (`transcription_ms` 775.6) |
| `turn_plan_ms` | 1238.7 |
| `llm_first_clause_ms` | 1544.6 |
| `tts_first_synthesis_ms` | 2457.7 |
| `tts_gap_ms` | 0.2 |
| `speech_end_to_playback_ms` | **5237.0** |

Against 5392.6ms recorded on 2026-09-02, end-to-end is unchanged. The planner
change committed earlier the same day measured 105-193ms standalone and
1238.7ms live, so it returned none of its saving in the app.

## Confirmed: concurrent GPU compute is expensive

`tools/contention_probe.py`, Chatterbox synthesis median of 2 runs per text,
with Whisper transcribing `voice_corpus/owner-wake-01.wav` continuously on a
background thread. qwen was not resident in any condition.

| condition | short | medium | skeptical |
|---|---|---|---|
| idle | 564.9 | 1055.2 | 1111.1 |
| Whisper on CUDA | 1521.0 | 3833.4 | 3314.5 |
| Whisper on CPU | 807.5 | 1553.1 | 1716.5 |

Whisper computing on the GPU costs Chatterbox **2.7-3.6x**. Moving that same
work to the CPU reduces the penalty to **1.4-1.5x**, the remainder being
ordinary CPU contention with the synthesis pipeline's own work.

This is a continuous-load stress, not steady state: Whisper ran 38 passes in
the CUDA window against 5 on CPU. It establishes the mechanism and the
direction, not the live delta.

### What CPU Whisper costs

Same clip, `voice_corpus/owner-wake-01.wav`, 2.366s, beam size 5, median of 3
warm runs:

| device | compute type | median | RTF | transcript |
|---|---|---|---|---|
| cuda | int8_float16 | 271.5ms | 0.115 | `Hey Vess, explain when the sky changes color.` |
| cpu | int8 | 2079.5ms | 0.879 | `Hey Ves, explain when the sky changes color.` |

CPU costs **+1808ms** on recognition and degrades the wake word to `Hey Ves`,
which still matches `hey vess` at edit distance 1 against the configured
tolerance of 2. Accuracy is worse but not broken on this one clip. One clip is
not an accuracy evaluation.

## Not confirmed: the cost of mere residency

Two runs of the same nominal condition disagree, so the effect of an idle
resident LLM on synthesis is **unresolved**.

`tools/benchmark_tts.py --engine chatterbox_turbo --runs 2`, warm medians:

| text | qwen resident | qwen unloaded |
|---|---|---|
| short | 928.8 | 1244.3 |
| medium | 1000.3 | 926.3 |
| skeptical | 1233.5 | 1125.5 |

No meaningful difference. But a later inline probe, same texts, same engine,
measured idle synthesis at 1436.2 / 2278.7 / 2284.1 with qwen resident against
571.6 / 1108.0 / 1340.9 minutes earlier with qwen unloaded — a 2-2.5x
difference in the condition the table above says costs nothing.

Something uncontrolled dominates. Candidates not eliminated: VRAM allocation
churn near the 8GB ceiling, desktop and browser GPU consumers changing between
runs, thermal state, and whether the Chatterbox instance was freshly
constructed or reused. The 2026-09-02 interpretation that pressure is
"primarily capacity, not a GPU compute unit pegged at 100%" is therefore
neither confirmed nor refuted by this pass.

Concurrent LLM generation on top of a resident LLM added comparatively little
in the one run that worked: 1459.0 / 2468.8 / 3089.2 against that run's idle of
1436.2 / 2278.7 / 2284.1, with 5 generation passes completed. An earlier
attempt at the same comparison recorded 0 passes because qwen had been
unloaded and never finished cold-loading inside the window; its numbers mean
nothing and are discarded.

## Resolved: it is capacity, and near the ceiling it stalls pathologically

`tools/contention_probe.py --llm --runs 4`, idle and LLM-busy synthesis
**interleaved** within one process so drift cannot be read as an effect, four
samples per cell, qwen resident and warm throughout:

| condition | short | medium | skeptical |
|---|---|---|---|
| idle | 1360.8 (1135.2-1685.7) | 1719.1 (1628.8-3436.5) | 2309.2 (2038.4-4987.9) |
| LLM generating | 2405.7 (1127.4-**3449546.2**) | 4788.5 (3413.7-10976.5) | 3940.3 (3718.0-4087.5) |

VRAM sampled per round: **7913, 7962, 7917, 7933 MiB** of 8192. Between 230 and
279 MiB free.

Three things follow, and the third is the important one.

**Concurrent LLM generation costs 1.8-2.8x.** Interleaving removes drift as an
explanation, so this pairing is real, and it is the pairing that was active
during the live turn: `llm_complete` arrived while clause one was still
synthesizing.

**Residency alone also costs about 2x.** Idle synthesis here measured
1360.8 / 1719.1 / 2309.2 with qwen resident, against 564.9 / 1055.2 / 1111.1
measured with qwen unloaded. That agrees with the inline probe recorded above
and disagrees with the `benchmark_tts.py` table. Two of three readings now say
residency is expensive. The `benchmark_tts.py` result is the outlier and should
not be trusted over the other two.

**At 97% VRAM occupancy, synthesis can stall for an hour.** One `short`
synthesis under concurrent generation measured **3449546.2ms** — 57 minutes for
`Sure.` — which is why the probe exceeded a ten-minute budget. `medium` also
reached 10976.5ms against a 1628.8ms idle floor. This is not a slowdown
distribution; it is the non-graceful degradation `CLAUDE.md` warns about:

> overflowing that drops throughput ~30x with no graceful degradation

So the 2026-09-02 interpretation was right after all. The constraint is
**capacity**, and concurrent compute is how capacity pressure becomes visible:
with 230-279 MiB free, two models wanting working memory at once produces
allocation thrash rather than a queue. The 2026-10-22 claim earlier in this
document that "VRAM occupancy alone costs nothing" is withdrawn.

This also explains why the planner change returned nothing live. 450ms removed
from a stage whose variance is measured in seconds is invisible.

### Consequences for the candidates

Candidate 1 (Whisper to CPU) now looks better than its own measurement
suggested: it frees VRAM *and* removes a concurrent GPU consumer. Candidate 3
(7B to 3B) moves from speculative to the leading change, because freeing
roughly 2.7GB is the only option that takes the system away from the ceiling
rather than rearranging work at it. Candidate 4 (serializing barge-in against
synthesis) is withdrawn entirely: `perception/interruption.py` is numpy peak
detection on the CPU, and `perception/audio.py:446` only reaches Whisper once a
candidate interruption is accepted, so barge-in contributes no GPU work during
ordinary speech and was not active during the measured turn.

### Tool note

`contention_probe.py` has no per-synthesis timeout, which is how one cell
absorbed 57 minutes. It needs one before the next pass, with the stall recorded
as a result rather than swallowed into a median.

## Measured: qwen2.5:3b removes the capacity cliff

Same interleaved probe, `--model qwen2.5:3b --runs 3`, with a 20000ms stall
guard added to the tool first. 3B is 2.2GB resident against 7B's 4.8GB.

Chatterbox synthesis, median (min-max):

| condition | short | medium | skeptical |
|---|---|---|---|
| idle, 3B | 508.3 (466.9-771.0) | 1017.4 (1004.8-1268.4) | 1241.9 (1214.9-1277.8) |
| LLM generating, 3B | 864.0 (809.7-933.4) | 1269.4 (1221.8-1346.6) | 1403.1 (1268.1-1491.3) |
| idle, 7B | 1360.8 | 1719.1 | 2309.2 |
| LLM generating, 7B | 2405.7 (max 3449546.2) | 4788.5 (max 10976.5) | 3940.3 |

VRAM during the 3B run: **6419, 6421, 6421 MiB** of 8192 — about 1770 MiB free,
against 230-279 MiB free with 7B. `"stall": null`.

Three things changed, not one:

1. **Idle synthesis returns to its clean baseline.** 508.3 / 1017.4 / 1241.9
   with 3B resident against 564.9 / 1055.2 / 1111.1 measured with no LLM
   resident at all. The ~2x residency penalty is gone, which confirms it was
   capacity and not the mere existence of a second model.
2. **The concurrency penalty shrinks from 1.8-2.8x to 1.1-1.7x.** Generation
   still costs something, as it should.
3. **The variance collapses.** Worst case across all cells is 1491.3ms against
   3449546.2ms. No stall guard was triggered. This is the difference between a
   slow system and an unpredictable one, and it matters more than the medians.

### The planner on 3B

Same measurement path as `tools/measure_planner.py`, median of 3 warm runs,
against the 7B figures recorded earlier the same day:

| request | 3B | 7B | output |
|---|---|---|---|
| `what are you looking at` | 77.3ms | 148.1ms | 7 tok, `{"tool_intent": false}` |
| `turn your eyes orange` | 297.6ms | 570.8ms | 28 tok, correct `set_color` call |
| `that was really frustrating...` | 221.3ms | 388.0ms | 16 tok, `{"tool_intent": false, "mood": "annoyed"}` |

3B still honors the omit-unless-changed instruction, still produces a valid
tool call, and still changes mood on an emotional turn. Instruction-following
holds on these three cases.

**Three planner cases are not a quality evaluation.** Nothing here tests the
response model's persona adherence, two-sentence discipline, or tone on 3B,
and that is the thing the owner cares about most. The compliance risk named
earlier in this document — a smaller model dropping one of several
simultaneous constraints — is untested.

### Not yet measured

The live `speech_end_to_playback_ms` with 3B. Every standalone improvement
measured today failed to appear in the app, so the 5237.0ms baseline stands
until a spoken turn says otherwise. No default is changed on this evidence.

## What a controlled experiment needs

The inconsistency above is a measurement-design failure, and the next pass
should fix it before trusting any placement comparison:

- nothing else running — no browser, no Spotify, no game, and the condition
  recorded rather than assumed
- `nvidia-smi` total and free VRAM sampled per run and stored beside each
  result, since per-process figures are unavailable under WDDM on this machine
- a fresh process per condition, so a reused Chatterbox instance cannot carry
  state between conditions
- conditions interleaved rather than run in blocks, so drift cannot be read as
  an effect
- at least 5 runs per cell with the median and spread reported, given the
  observed run-to-run variance on `short`
- the live `speech_end_to_playback_ms` as the acceptance number, because every
  finding so far that looked good standalone failed to appear in the app

## Candidate placements, with the evidence available

1. **Whisper to CPU, everything else unchanged.** The one candidate with direct
   evidence. Costs about +1808ms of recognition, removes the 2.7-3.6x synthesis
   penalty whenever Whisper and Chatterbox overlap. In the live sequential path
   they overlap only during barge-in, which `config.json` currently enables, so
   the live saving is probably smaller than the probe suggests. Needs the live
   measurement before adoption.
2. **Smaller Whisper on GPU.** Keeps recognition fast and may reduce the
   concurrent-compute cost without the CPU penalty. Unmeasured. Requires owner
   speech accuracy data, which the corpus cannot currently provide at 2 clips.
3. **7B to 3B.** Frees roughly 2.7GB and would make the vision tier possible at
   all. Its effect on latency is unknown while the residency question is
   unresolved, and it trades instruction-following.
4. **Do not overlap stages.** Serialize barge-in transcription against
   synthesis rather than moving models. Cheapest to try, no model changes, and
   directly targets the mechanism this pass confirmed.
5. **Response-length policy.** The 2026-09-02 checkpoint already noted a
   two-clause answer to `what's 2 plus 2`. A shorter answer is less synthesis,
   and `Sure.` costs 564.9ms against 1111.1ms for a full sentence. Independent
   of placement entirely.

Candidate 4 is the one this pass would start with: it addresses the confirmed
mechanism, needs no model change, and cannot make recognition worse.

## Still open from the 2026-09-02 checkpoint

Questions 1, 2, 3, 4, 5, 7, 8, 9 and 10 remain open. This pass answered only
question 6, and answered it partially.

Two items from that checkpoint are now measured and can be closed as facts:
Chatterbox has a floor of roughly 565-930ms for `Sure.` and scales only weakly
with length, so shortening the first clause is worth a few hundred milliseconds
rather than seconds; and clause pipelining already achieves `tts_gap_ms` of
0.2, so question 5's one-ahead shape is working as intended.

## Acceptance targets

The 2026-09-02 targets stand and none are currently met:

| target | current |
|---|---|
| endpoint + transcription under 1.0s | 1233.6ms |
| LLM first clause 0.5-0.8s | 1544.6ms |
| first TTS audio 1.0-1.5s | 2457.7ms |
| speech-end-to-audible 2-3s | 5237.0ms |
| clause gap imperceptible | 0.2ms — met |
