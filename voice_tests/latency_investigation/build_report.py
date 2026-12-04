"""Build the report from recorded measurements, without synthetic latency data."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PHASES = ("before", "after", "replay_before", "replay_after")
reports = {p: json.loads((ROOT/(p+".json")).read_text(encoding="utf-8")) for p in PHASES}
summaries = {p: r["responses"][0]["summary"] for p, r in reports.items()}
for p, r in reports.items():
    assert r["real_kokoro_inference"] and r["pcm_cache_disabled"] and r["physical_speaker_write"]
    assert not summaries[p]["cached_audio"]
    assert (r["voice"], r["speed"]) == ("am_michael", .9)
assert reports["before"]["phrases"] == reports["after"]["phrases"]
assert reports["replay_before"]["phrases"] == reports["replay_after"]["phrases"]
original = json.loads((ROOT/"runtime_before_stages.json").read_text())[0]
comparison = {"original_runtime_trace": original, "first_phrase": summaries,
              "physical_acoustic_onset_measured": False, "target_ms": 1500,
              "target_met": summaries["after"]["durations_ms"]["first_text_to_pcm_ms"] < 1500}
(ROOT/"comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

def table(key):
    lines = ["| Stage / timestamp (ms) | Live before | Live after | Replay before | Replay after |",
             "|---|---:|---:|---:|---:|"]
    for stage in summaries["before"][key]:
        values = [summaries[p][key][stage] for p in PHASES]
        lines.append("| "+stage+" | "+" | ".join("unknown" if v is None else f"{v:.2f}" for v in values)+" |")
    return "\n".join(lines)

text = """Measured ULTRON latency investigation, 2026-11-15.

The 1500 ms target was **not reached**. The final real Live route measured
@LIVE_BEFORE@ ms before and @LIVE_AFTER@ ms after. Identical captured transcript
replay measured @REPLAY_BEFORE@ ms before and @REPLAY_AFTER@ ms after. The final
replay was slower overall despite its faster DSP. These individual runs do not
establish a consistent end-to-end improvement. Kokoro CPU inference remains the
main unresolved cost; its computation is unchanged by the retained fixes.
Inference varies between runs, and CPU load/frequency were not isolated. Live
transcript delivery also varies. The reliable measured improvement is the DSP
stage, plus removal of the unnecessary complete-clause idle wait.

The closest retained application trace to the reported 6578 / -3765 ms pair is
`342fc00bfe13`: first transcript 0.02, last update used 1142.31, phrase ready
1315.08, TTS job start 1315.72, inference 1327.71–6088.68, DSP
6088.71–6545.16, application playback queue 6565.95, speaker dispatch 6568.67,
Live turn end 10332.51 ms. It reconstructs 6565.93 ms to the application queue,
and queue-minus-turn-end = -3766.56 ms. It is a close matching trace, not an exact
reconstruction of the original console aggregate. The original wording was not
logged, so this 39-character phrase cannot be reproduced exactly.

That trace breaks down as 1142.29 ms transcript accumulation; 172.77 ms after
the last update; 0.64 ms bridge queue; 11.99 ms worker/setup (the old trace cannot
separate them); **4760.97 ms Kokoro inference**; 0.03 ms conversion; 456.45 ms
DSP; 20.79 ms PCM preparation/handoff; and 2.72 ms playback queue. Inference is
about 73% of the wait. PCM was submitted about 3.77 seconds BEFORE Live turn
completion. The negative metric is signed event ordering, not a waiting delay.

The profiler in `cpu_profile.json` measured 2074.86 ms inside 83 oneDNN
convolutions. The installed Kokoro generator yields a completed phrase waveform
after model inference, rather than providing a streaming decoder waveform.
Keeping the model warm removes loading from the response path, but does not
remove this computation. Waiting for the complete Live turn was not the cause.

The final runtime changes:

- Use one perf_counter clock for aggregates and every stage. Attribute the last
  transcript actually used to each phrase. Measure bridge, executor and model
  lock waits separately. Unknown stages remain unknown, including cache hits.
- Dispatch grammatically complete comma/semicolon/colon/dash clauses after the
  existing 20 ms punctuation grace instead of the 180 ms generic idle wait;
  dispatch a complete clause with following text immediately. Arbitrary
  transcript chunks and noun/auxiliary fragments still accumulate. This fixes
  the approximately 173 ms avoidable wait found in the older trace. The benchmark
  sentence ends in a period and already used punctuation grace before this fix.
- Execute independent historical main and growl Pedalboards concurrently on
  persistent workers. Await both branches before mixing/reset. All filter
  settings, order inside each branch, mixing, saturation and limiting remain
  historical. DSP fell @DSP_LIVE_BEFORE@→@DSP_LIVE_AFTER@ ms on Live;
  @DSP_REPLAY_BEFORE@→@DSP_REPLAY_AFTER@ ms on replay.
- Submit PCM as each native Kokoro result finishes, retaining all results in
  order. Preserve the nonblocking Live pump, warmed single model worker,
  cancellation epochs, bounded provider queue and stale-audio checks.
- Record speaker_write_call inside the actual stream.write worker. This is a
  software playback boundary, not a physical acoustic onset measurement. The
  older capture has only the dispatch estimate; the final capture records the
  actual API-call time. Avatar scheduling and viseme handling are unchanged.

No model, engine, voice, speed, playback rate, pronunciation substitution, API
key, saved Gemini mode, or historical effect parameter was changed. Michael
remains `am_michael`, speed 0.90, 24 kHz, -5 semitones and the recovered DSP.
Warmup and inference share one persistent worker and one loaded model throughout
the Live bridge's lifetime. Interruption invalidates pending text and PCM;
in-progress PyTorch calls cannot be force-killed, and their late output is dropped.

The experimental FP32 convolution prepacking was **rejected and removed from
the runtime**. Alternating actual inference runs in `prepack_validation.json`
gave native 2.483/2.491/2.698 seconds and packed 2.553/2.463/2.590 seconds:
no consistent useful gain. Raw samples also differed slightly (max 0.00000247),
which the nonlinear historical DSP amplified in waveform comparison. There was
no reason to accept this additional change. Its code is retained only as
`prepack_experiment.py`; the experimental Live/replay captures are explicitly
named `experimental_*` and are not the final reported result. Disabling oneDNN
made inference slower; denormal flushing did not help. Neither was retained.

The real Live before/after requests used the saved Gemini key/model and the
actual `_open_session` implementation from main.py, without creating a Qt
application. Both requested and produced exactly:

> The system is operating normally. I will take care of that immediately.

The first spoken phrase is 32 characters. This is a controlled replacement
benchmark, not a claim that the unknown 39-character startup phrase now has the
same latency. `before_source.json` preserves actual Live transcript deltas and
arrival targets. Replay feeds these unchanged through the bridge, actual
uncached Kokoro inference, actual ULTRON DSP, and the selected sounddevice
speaker. Replay itself has no Live connection. The Live runs do. All four runs
disable the PCM cache, assert real inference occurred, and save generated WAVs.
They use the real application session opener and speaker, not the complete Qt
application/physical microphone barge-in environment.

Every independent interval follows below. Accumulation ends at the last source
update used for the first spoken phrase; segmentation measures from that update
to phrase ready. Non-overlapping intervals telescope from first transcript to
stream.write. Totals and signed turn-end offset are additional derived values,
not additional waits. Rounding can display a short interval as 0.00 ms.

""" + table("durations_ms") + """

All source event timestamps, relative to the same per-response origin:

""" + table("points_ms") + """

Full event lists and flags are in `before.json`, `after.json`,
`replay_before.json`, `replay_after.json`; generated speech is in the matching
WAV files. The original metrics are in `runtime_before_stages.json`; machine
readable stage comparison is `comparison.json`. Physical audible onset is not
measured: there was no DAC timestamp/loopback capture. main.py still logs the
existing avatar schedule's estimated nonquiet onset, clearly marked as an
estimate. Speaker submission, successful write return and queue-underflow
estimates are recorded separately.

Validation: 82 tests passed using `python -m unittest discover -s tests`.
They cover order/multiple sentences, World Cup chunk fragmentation, numbers and
abbreviations, complete clauses, repeated rapid responses, a responsive Live
reader during synthesis, interruptions and stale output, microphone/tool
delegation, real provider PCM/viseme routing, timestamp arithmetic and sign.
An independent recovered-source oracle compares the parallel DSP bit for bit
on synthetic samples and a recorded speech signal. The final model computation
is unchanged. No claim of a new listening assessment or physical microphone
barge-in test is made by these unit tests.

To activate, restart MARK LVII with the existing **GEMINI + ULTRON** selection.
The configuration is loaded when the bridge is created. No key or provider
change is needed. The separate **GEMINI LIVE** native-audio option remains.
`config/ultron_voice.json` exposes `latency.parallel_dsp` (true); false selects
the same historical chain with sequential execution. Current timing summaries
appear in the activity log and `logs/ultron_speech.jsonl`.

To reproduce after measurements: `python -m
voice_tests.latency_investigation.live_benchmark live_check`. Use
`replay_before` / `replay_after` to compare retained source timing, then run
`python -m voice_tests.latency_investigation.build_report` to regenerate tables
from the retained before/after captures. The original Live baseline is protected
against accidental overwrite. A new Live run requires network access and uses
the saved key; each benchmark actually plays its generated audio.

Files changed for this investigation: `main.py`; `core/speech_trace.py`;
`core/speech_text.py`; `core/ultron_voice.py`;
`providers/engine_gemini_ultron.py`; `providers/tts_kokoro.py`;
`config/ultron_voice.json`; `tests/test_speech_latency.py`;
`tests/test_recovered_voice.py`; `voice_tests/README.md`; and the benchmark,
profiler, snapshots, measurements, WAVs and this report under
`voice_tests/latency_investigation/`.
"""
for phase in PHASES:
    name = phase.upper()
    live_name = "LIVE_"+name if not phase.startswith("replay") else name
    text = text.replace("@"+live_name+"@", f"{summaries[phase]['durations_ms']['first_text_to_pcm_ms']:.2f}")
    text = text.replace("@DSP_"+live_name+"@", f"{summaries[phase]['durations_ms']['ultron_dsp_ms']:.2f}")
(ROOT/"report.md").write_text(text, encoding="utf-8")
print(json.dumps({"target_met":comparison["target_met"], "live_before_ms":summaries["before"]["durations_ms"]["first_text_to_pcm_ms"],
                  "live_after_ms":summaries["after"]["durations_ms"]["first_text_to_pcm_ms"]}))
