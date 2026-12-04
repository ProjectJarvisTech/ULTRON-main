# Conversation latency, pace and pronunciation results

The earlier four-word / 180 ms idle flush caused mid-expression cuts. Its
arbitrary whitespace/character fallback could split nouns and auxiliary phrases.
The baseline World Cup replay reproduced exactly three synthesis calls:
`Tickets for the World` / `Cup final are expected to be` / `quite costly.`
Each independent call reset prosody and added native leading/trailing padding.
The baseline short clip contained about 460 ms leading and 710 ms trailing quiet.

The current segmenter uses sentences and complete grammatical clause boundaries,
never an idle event or character count alone. A 20 ms punctuation lookahead
protects quotes/ellipses. Numbers, dates, abbreviations and token fragments stay
in context. Raw word order is retained. Conservative edge trimming occurs after
the unchanged historical DSP, with quiet margins and a four-millisecond fade.
Only original Misaki normalization and explicitly configured pronunciation
overrides are used. The dictionary is empty because the measured World Cup G2P
already produces the expected phonemes; the observed defect was segmentation.

## First PCM, before / after

Times start at the replayed first Live response event and include text assembly,
real cached Kokoro inference, unchanged DSP and provider delivery. These are not
microphone-to-ear or live-network timings. Warmup is excluded. Same CPU; single
observations, not statistical confidence intervals. Cache hits are explicit.

| Case | Before, 0.75 | After, 0.90 | Synthesis phrases | Cache used after |
| --- | --- | --- | --- | --- |
| short | 3.575 s | 3.274 s | 1 -> 1 | no |
| world_cup | 2.547 s | 5.395 s | 3 -> 1 | no |
| multiple | 3.504 s | 0.021 s | 2 -> 2 | yes |
| long | 6.204 s | 5.620 s | 5 -> 5 | no |

Rapid repeated response: **22.2 ms** from the
bounded in-memory PCM cache. Uncached cases still pay CPU model inference time.

The World Cup first PCM is later because it now contains the complete sentence,
rather than an incoherent fragment. This tradeoff is intentional and is not
reported as a startup improvement. Its full clip is 8.725
-> 4.290 seconds, and estimated response
completion is 12.00
-> 9.69 seconds.
Estimated underflows: [723.7140999990607] ms before;
[] ms after. Speaker timing is
modeled at 24 kHz, not measured acoustically.

## Native speed auditions, same DSP and 24 kHz output

| Kokoro speed | World Cup sentence duration | Approx. words/minute | Clipped samples |
| --- | --- | --- | --- |
| 0.85 | 4.535 s | 158.8 | 0 |
| 0.90 | 4.295 s | 167.6 | 0 |
| 0.95 | 4.170 s | 172.7 | 0 |

The user selected **0.90**. Pitch remains -5 semitones and all historical EQ,
compression, growl, reverb and saturation parameters remain unchanged. Playback
sample rate was not altered. WAVs: `speeds_0.85_1.wav` through `speeds_0.95_5.wav`,
numbered in the order of the five requested test sentences.

All five 0.90 test lines are one synthesis phrase each, return phonemes, and have
zero clipped samples. `speeds_results.json` retains the actual phoneme strings.
World Cup: `wˈɜɹld kˈʌp`. These automated checks do not certify perceived
pronunciation/naturalness. No audio-listening input is available to the assistant
in this session; the WAVs were made available for human audition, and the user
selected the speed. No subjective listening result is invented.

`world_cup_tokens.json` also records native Kokoro word/phoneme timing for the
complete sentence. World and Cup are contiguous predicted tokens (1.4625 s
boundary in that run), as are be and quite (3.4625 s). These are model token
timings, not an acoustic guarantee, and no transport/synthesis boundary occurs
at either point. The measured remaining 350 ms internal quiet interval is not
removed: blindly deleting internal pauses would damage natural syllable timing.

## Runtime instrumentation

`logs/ultron_speech.jsonl` records monotonic timestamps for response start, first
transcript, phrase-ready, Kokoro inference start/end, DSP start/end, trimming,
cache hits, queue submission, speaker writes and estimated gaps. Revisions with
the same response ID include later playback events. Original text/credentials
are not written to this timing log. The first nonquiet playback submission has
an estimate using the existing avatar schedule, explicitly marked as unmeasured
physical audibility. Actual acoustic output requires DAC timing/loopback or a
microphone measurement, which was not performed.

Regression tests exercise rapid turns, interrupted partial text, cancellation
during synthesis/full queues, quote/number/abbreviation boundaries, deliberate
repetition, dictionary matching, cache invalidation and real main.py playback /
viseme routing. The receive loop remains asynchronous; the existing persistent
inference worker, warmup and queue/device selection remain in use.

## Changed runtime files

- `providers/engine_gemini_ultron.py`: contextual segmentation and per-response timing.
- `providers/tts_kokoro.py`: native normalization overrides, transport cleanup,
  bounded repeat cache and event-driven queue wakeup instead of 5 ms polling.
- `core/speech_text.py`: text assembly and targeted pronunciation dictionary.
- `core/speech_audio.py`: segment-edge cleanup, separate from voice DSP.
- `core/speech_trace.py`: queue-compatible timing metadata and diagnostic logging.
- `main.py`: playback/viseme timing instrumentation; same PCM and device path.
- `core/ultron_voice.py`: configuration defaults/schema only for speed and speech
  transport; the recovered DSP implementation is unchanged.
- `config/ultron_voice.json`: speed 0.90 and configurable speech/latency controls.
- `config/kokoro_pronunciation.json`: optional exact-expression phoneme overrides.

Tests: `test_speech_text.py`, `test_gemini_ultron.py`, `test_ultron_voice.py`,
`test_recovered_voice.py`. Benchmark/report generators:
`voice_tests/conversation_benchmark.py`, `voice_tests/conversation_report.py`.
`voice_tests/inspect_pronunciation.py` records native token timing evidence.
`voice_tests/generate_samples.py` and `voice_tests/verify_live_ultron.py` now
include the configured transport-edge cleanup when comparing provider PCM.
The historical comparison helper was pinned to speed 0.75 with transport cleanup
disabled so it remains a valid old-renderer audit. `voice_tests/README.md` documents
the current conversation controls. Original before-code/config snapshots are in
`voice_tests/conversation/before/`; measured before/after/speed WAVs and JSON are
preserved beside this report.
