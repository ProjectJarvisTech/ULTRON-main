Measured ULTRON latency investigation, 2026-11-15.

The 1500 ms target was **not reached**. The final real Live route measured
4299.98 ms before and 3780.72 ms after. Identical captured transcript
replay measured 3747.72 ms before and 3945.58 ms after. The final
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
  historical. DSP fell 338.73→191.03 ms on Live;
  304.26→195.16 ms on replay.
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

| Stage / timestamp (ms) | Live before | Live after | Replay before | Replay after |
|---|---:|---:|---:|---:|
| phrase_accumulation_ms | 762.59 | 567.74 | 757.00 | 772.45 |
| segmentation_after_last_update_ms | 7.59 | 24.72 | 16.72 | 15.43 |
| bridge_queue_wait_ms | 0.08 | 0.32 | 0.22 | 0.21 |
| provider_setup_ms | 0.05 | 0.08 | 0.08 | 0.08 |
| worker_queue_wait_ms | 0.12 | 0.22 | 0.25 | 0.15 |
| worker_setup_ms | 2.77 | 3.75 | 5.23 | 3.40 |
| model_lock_wait_ms | 0.01 | 0.01 | 0.02 | 0.01 |
| pre_inference_setup_ms | 0.09 | 0.17 | 0.18 | 0.17 |
| kokoro_inference_ms | 3177.76 | 2983.53 | 2653.36 | 2948.84 |
| conversion_before_dsp_ms | 0.06 | 0.06 | 0.06 | 0.06 |
| ultron_dsp_ms | 338.73 | 191.03 | 304.26 | 195.16 |
| pcm_preparation_ms | 9.84 | 8.75 | 10.00 | 9.32 |
| provider_delivery_ms | 0.31 | 0.33 | 0.35 | 0.29 |
| receive_queue_handoff_ms | 0.23 | 0.17 | 0.10 | 0.16 |
| playback_queue_wait_ms | 0.18 | 0.76 | 0.07 | 0.58 |
| first_text_to_pcm_ms | 4299.98 | 3780.72 | 3747.72 | 3945.58 |
| first_text_to_playback_ms | 4300.39 | 3781.65 | 3747.89 | 3946.32 |
| pcm_minus_live_turn_end_ms | -479.52 | -993.21 | -1021.83 | -831.16 |

All source event timestamps, relative to the same per-response origin:

| Stage / timestamp (ms) | Live before | Live after | Replay before | Replay after |
|---|---:|---:|---:|---:|
| first_transcript | 0.04 | 0.02 | 0.04 | 0.03 |
| last_transcript_for_first_phrase | 762.62 | 567.76 | 757.04 | 772.48 |
| phrase_ready | 770.21 | 592.49 | 773.76 | 787.91 |
| tts_job_start | 770.29 | 592.80 | 773.98 | 788.12 |
| worker_submit | 770.34 | 592.88 | 774.05 | 788.20 |
| tts_worker_start | 770.46 | 593.10 | 774.31 | 788.35 |
| model_lock_wait_start | 773.23 | 596.85 | 779.53 | 791.74 |
| model_lock_acquired | 773.23 | 596.87 | 779.55 | 791.76 |
| kokoro_start | 773.32 | 597.04 | 779.73 | 791.93 |
| kokoro_end | 3951.08 | 3580.57 | 3433.09 | 3740.77 |
| dsp_start | 3951.14 | 3580.63 | 3433.15 | 3740.83 |
| dsp_end | 4289.87 | 3771.66 | 3737.41 | 3935.99 |
| pcm_enqueue | 4299.70 | 3780.41 | 3747.41 | 3945.31 |
| pcm_delivered | 4300.01 | 3780.74 | 3747.76 | 3945.60 |
| playback_queue | 4300.25 | 3780.91 | 3747.86 | 3945.77 |
| playback_write | 4300.43 | 3781.67 | 3747.93 | 3946.35 |
| live_turn_end | 4779.54 | 4773.95 | 4769.59 | 4776.76 |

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
