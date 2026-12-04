# ULTRON voices

## Deep-Vocal in Gemini + ULTRON

Open **Settings → Engine & Providers**, choose **GEMINI + ULTRON** and
**Deep-Vocal (Christopher)**, then click **SAVE & APPLY**. This is the default
for existing Gemini + ULTRON settings that used the previous Deep-Vocal preset.
The activity log names Microsoft Christopher Neural when the session connects.

| Mode | Hearing and responses | Audible speech |
| --- | --- | --- |
| Gemini Live (`gemini`) | Existing Gemini Live session | Native Gemini PCM |
| Gemini + ULTRON (`gemini_ultron`) | Same Gemini Live session | Christopher Neural with Deep-Vocal effects by default |
| My Own Setup (`pipeline`) | Selected STT and LLM providers | Selected TTS provider |

The reference voice uses Microsoft `en-US-ChristopherNeural` at `+15%` and
`-18Hz`. Replies written predominantly in Devanagari use `hi-IN-MadhurNeural`
at `+15%` and `-15Hz`. The bridge sends one continuous reply to Microsoft
for synthesis, with tool calls as boundaries. The speaker and echo guard use
the processed audio, and the avatar uses the same speech before effects. The
bass effect fades to zero during quiet pauses. [Reference voice settings](https://github.com/AbuZar-Ansarii/Ultron/blob/1f16aa19e15e160fd434132c965aded489029a9d/memory/config_manager.py#L195-L207)
and [reference synthesis](https://github.com/AbuZar-Ansarii/Ultron/blob/1f16aa19e15e160fd434132c965aded489029a9d/core/tts.py#L469-L526).

**Deep-Vocal (Gemini Charon)** is available in the same menu. It applies the
effect to Gemini's streamed audio and avoids a second speech service.

## Kokoro / ULTRON

To return to the previous voice, select **Kokoro / ULTRON** under **GEMINI +
ULTRON**, leave **Speak responses** enabled, and click **SAVE & APPLY**.

The Kokoro bridge is `providers/engine_gemini_ultron.py`. It does not initialize
Whisper or the `openai_compat@gemini` text endpoint. Microphone input, images,
tool calls/results, conversation history and resumption all stay on the Live
session. Source turn completion waits for queued Kokoro synthesis before it is
reported to the existing receive loop. Interruption cancels synthesis, discards
stale text/PCM and resets DSP through the Kokoro provider. Push-to-talk release
ends the Live input audio stream. Both modes retain the original 24 kHz mono
int16 playback queue, output-device selection, audio-driven visemes and echo
reference, so the avatar and echo guard use the processed Kokoro audio.

Native-audio Live models require the AUDIO modality and provide response text
through output transcription ([Google documentation](https://ai.google.dev/gemini-api/docs/live-api/capabilities)).
The bridge therefore discards native Gemini audio locally; server-side audio
generation still occurs. Transcript availability and local synthesis add latency.
Speech failures are reported and never fall back to native Gemini audio in this
mode. Disabling DSP in its JSON intentionally gives dry Kokoro; the route log
shows `DSP off` in that case.

## Optional voice for an independent pipeline

Select **Kokoro / ULTRON** under Settings -> Engine & Providers -> Optional
Pipeline Voice while keeping **Gemini Live** selected. This saves the voice for
**My Own Setup** without activating a different conversation engine. In pipeline
mode, the same selection appears under **Speaking**. This adapter uses the installed
Kokoro `KPipeline` API and emits processed 24,000 Hz, signed int16, mono PCM.
The existing speaker queue, selected output device, interruption handling and
audio-driven avatar visemes receive that PCM. Gemini Live is unchanged and
remains selected, as requested. A local pipeline also needs STT and LLM providers;
this change does not create or select those on your behalf.

**Google Gemini (text API)** is a pipeline/background language-model provider,
separate from the **Gemini Live** conversation mode. An empty provider API-key
field uses the saved Gemini key for Google's HTTPS endpoint. An explicit
provider key overrides it without changing the Live key. If neither exists,
configure Settings -> Engine & Providers -> My Own Setup -> Thinking -> API key.
Kokoro itself does not require an API key. Saved pipeline slots are inactive
while Gemini Live is selected.

## Tuning

The current conversational speed is **0.90**, selected by the user after
auditions at 0.85, 0.90 and 0.95. The historical 0.75 rendering remains an audit
reference, not the current pace. See [conversation/report.md](conversation/report.md)
for before/after timings, pause measurements, pronunciation WAVs and limitations.
The recovered DSP settings and implementation are unchanged by this pace fix.

The defaults now come from the recovered `WORK/Mark-X.1-main/ultron_voice.py`
and `voice.py`, also found in `WORK/Mark-LII-main`. The newer 0.92 / -2 preset
was not the historical approved voice. The preserved source, saved reference
WAV and SHA-256 provenance are in `voice_tests/recovered/`.

Edit `config/ultron_voice.json`, then restart the application to reload it.
All processing settings and the provider's voice/speed live there. The legacy
`core.tts` factory also uses these defaults, while retaining explicit voice/speed
overrides supplied by old callers.

| Setting | Default | Adjustment |
| --- | --- | --- |
| `enabled` | `true` | `false` gives original Kokoro samples, no DSP or tail |
| `kokoro_voice` | `am_michael` | Name of an installed Kokoro voice |
| `speed` | `0.90` | User-selected Kokoro native speed; historical audit uses 0.75 |
| `pitch.semitones` | `-5` | Independent of speed; supported range -12 to 0 |
| `pitch.preserve_formants` | `false` | Exact historical Rubber Band PitchShift; set true for a separately auditioned formant-locked variant |
| EQ | Low shelf +3 dB / 90 Hz; peaks +2 / 180 Hz, -3 / 350 Hz, -2 / 2.5 kHz; high shelf -4 / 8 kHz | Exact recovered filter types; peak Q 1.0; no high-pass by default |
| Compression | -18 dB, 4:1, 5 ms attack, 120 ms release | Followed by 3 dB gain |
| Reverb | Room size 0.25, damping 0.5, wet 0.10, dry 0.90 | Original Pedalboard FreeVerb, before growl mixing |
| `growl` | Enabled, -12 semitones, 18% mix | Original parallel raw-source branch: +4 dB shelf / 100 Hz, -8 dB shelf / 1.5 kHz, 12 dB drive; optionally disable |
| Saturation | 8 dB drive, 11% mix | Applied after main/growl mixing |
| Echo / exciter / comb | Disabled / zero mix | These were not in this recovered implementation |
| `limiter.ceiling_db` | approximately `-0.1755` | Original 0.98 peak ceiling; scale only a full native synthesis segment if needed, never individual transport chunks |

The recovered default uses the exact historical Pedalboard `PitchShift` operators.
Those operators use Rubber Band but do not expose a formant-lock control. To
avoid silently changing the approved voice, the default preserves their actual
behavior. `pitch.preserve_formants=true` substitutes Rubber Band time_stretch at
unit duration with explicit formant preservation for the main voice. This is a
distinct configurable variant, provided as an A/B WAV rather than called an
exact historical restoration. Speed is never used as a substitute for pitch.

For latency, `latency.first_phrase_chars=72`, `phrase_chars=160`,
`flush_ms=180`, and `min_words=4` govern early text dispatch. These values are
thresholds for complete clauses, never permission to cut at arbitrary words.
Complete sentences dispatch with a 20 ms punctuation lookahead, without waiting
for turn_complete. Idle buffers only release complete punctuated clauses;
long buffers may release a conservative complete subject/verb conjunction
boundary. "World Cup" and trailing auxiliary verbs stay in the sentence.
Inference/DSP
stay off the event loop, the Kokoro model stays cached, and transport slices
remain 50 ms. Runtime timing logs report first-text-to-PCM and whether the first
PCM preceded Live turn completion. A slower synthesis speed is preserved rather
than speeding up the approved voice to conceal latency.

Model warmup runs on the persistent inference worker. Gemini Live accepts
requests as soon as it connects. Replies appear in the activity log while the
voice loads and remain available if it cannot start. `latency.cpu_threads=8` caps
Kokoro at eight CPU threads or the available logical CPU count, whichever is
lower. The previous four-thread profile is in `recovered/cpu_latency_profile.json`.
Startup wait is recorded separately from warm inference in the speech trace.

The subsequent measured Live investigation is in
[latency_investigation/report.md](latency_investigation/report.md), with every
independent first-phrase stage and captured Live transcript source. It includes
real Gemini connections, actual uncached Kokoro inference, DSP and selected
speaker writes. The 1500 ms target remains unmet on this CPU. Parallel main/growl
DSP (`latency.parallel_dsp`) preserves the recovered processing exactly; CPU
convolution prepacking was tested and rejected. All current response aggregates
and stage events share `perf_counter`; negative PCM-minus-Live-end means PCM
preceded turn completion. Physical audible onset is not measured by these logs.

`speech` controls quiet edge trimming, four-millisecond fades and a bounded
eight-entry in-memory cache of short repeated phrases. No inter-word pauses are
removed and no playback rate, pitch or DSP effect setting changes. Disable
`speech.trim_boundary_silence` to audition original segment padding. Set
`speech.cache_entries=0` to measure every response uncached. The cache key includes
text, voice, speed, DSP settings and pronunciation overrides.

`config/kokoro_pronunciation.json` supports exact whole-word/phrase phoneme
overrides via Misaki's [documented syntax](https://github.com/hexgrad/kokoro/blob/main/demo/app.py).
Its default dictionary is empty: the five measured lines produce phonemes and
World Cup already maps to `wˈɜɹld kˈʌp`; the reported defect came from cuts. Add
only verified troublesome expressions, e.g. an entry of the form
`"World Cup": "wˈɜɹld kˈʌp"`. Displayed/logged Gemini wording is preserved.
Numbers, dates and abbreviations use Kokoro/Misaki's native context normalization.

`latency.trace_enabled=true` writes `logs/ultron_speech.jsonl` with response,
transcript, phrase, inference, DSP, queue and playback timestamps. Playback gaps
and the first nonquiet submission are estimates; physical audible onset is not
claimed without DAC timestamps or loopback. `SpeechTrace` errors do not stop speech.

Each effect group has its own `enabled` switch except pitch, which is bypassed
at zero semitones. Invalid JSON/settings produce a logged warning and dry audio.
Initialization/processing failures are logged and fall back to dry Kokoro. No
engine, DSP dependency or model is installed by this change.

## Streaming interface

```python
from core.ultron_voice import UltronVoice

voice = UltronVoice(sample_rate=24000)
for native_kokoro_segment in generated_segments:
    processed = voice.process_segment(native_kokoro_segment)
    # Slice processed samples into transport chunks AFTER processing.
voice.reset()  # interruption/cleanup; every segment already resets the old chain
```

A processor belongs to one worker. The adapter reuses recovered plugin objects
within its utterance and resets them at the same native segment boundaries as
the historical voice.py. Interruption marks the worker cancelled;
that worker discards queued DSP output and resets its private processor. Even if
an in-flight PyTorch call completes late, it cannot enter the next response.
Kokoro inference and an individual Pedalboard call cannot be killed midway; a subsequent inference waits
for the previous model call to release the model lock.

## Auditions and checks

- `recovered/historical_reference.wav`: original archived Michael reference, unchanged.
- `recovered/current_recovered.wav`: newly generated audio through the recovered current chain.
- `recovered/regenerated_original.wav`: the same generated input through the unmodified recovered source.
- `recovered/formants_preserved_variant.wav`: explicit formant-locked alternative, not an exact historical match.
- `recovered/comparison.json`: source equality, archived-sample comparison, provider routing and DSP timing.
- Older top-level audition WAVs/results with speed 0.92 document the newer unapproved preset; they are not historical reference audio.
- `ultron_consecutive_sentences.wav`: finished/reset between Kokoro sentence chunks.
- `ultron_interrupted_then_new.wav`: cut-off speech, 200 ms silence, clean new speech.
- `results.json`: measured peaks, RMS, durations, clipping counts and DSP timing.

Run regression tests with:

```powershell
python -m unittest discover -s tests -p test_ultron_voice.py -v
```

Regenerate real auditions with:

```powershell
python -m voice_tests.generate_samples
```

The generator writes fresh default-preset samples to `voice_tests/historical_auditions/`.
To reproduce the independent historical-source comparison:

```powershell
python -m voice_tests.compare_recovered_voice
```

Verify the new Live routing with genuine cached Kokoro and real DSP:

```powershell
python -m voice_tests.verify_live_ultron
```

This writes `gemini_ultron_routed.wav` and `gemini_ultron_route_results.json`.
It replays actual SDK-shaped transcript/native-audio messages (no network call),
runs real installed Kokoro inference, verifies the output against independently
processed source samples, and proves native audio was suppressed. Regression
tests also execute main.py's actual receive/playback methods with a captured
speaker writer and check that both device output and viseme analysis receive
exactly the processed PCM. These checks do not include a live microphone/network
conversation or a subjective listening review.

The generator explicitly uses offline mode and requires the existing cached
Kokoro model and voice. It validates real provider PCM against the audition,
chunk sizes 97/256/1200/4093, exact bypass, resets, consecutive utterances and
output peaks. Unit tests additionally exercise single-sample chunks, pitch
frequency/duration, failed effects, cancellation during inference and full queues.

The current provider uses `process_segment`, which reproduces the old complete
Kokoro segment processing and adds no further audio-collection wait. PitchShift
streaming on installed Pedalboard 0.9.25 was measured to withhold about a second
of audio; that path is deliberately not used. DSP time is measured separately
from Kokoro generation time. Reverb is reset/truncated at original boundaries.
The existing NumPy `process`/`flush` API remains available for arbitrary chunk
streaming with 74.7 ms lookahead and approximate formant compensation, but it is
not the recovered reference renderer and is not used by the current provider.
Its extra stream-only reverb/comb/exciter controls do not affect the recovered
chain. The saved WAVs need a listening review to judge subjective
clarity and how closely the timbre matches the desired character; numerical
checks alone do not establish that.

## Christopher ULTRON 0.65x audition

Select **Deep-Vocal Christopher (ULTRON 0.65x)** in Settings -> Engine &
Providers -> GEMINI + ULTRON, then **SAVE & APPLY**. The existing
`deep_vocal_metallic` ID is retained, so saved metallic selections use this
refinement when the voice provider is next created. The original **Deep-Vocal
Christopher**, Kokoro settings and conversation architecture are unchanged.

Run `python -m voice_tests.audition_christopher_metallic` to render three matched
WAVs through the actual speech provider. All say: "Good morning, sir. I'll fetch
the latest news for you." They use the same bundled Microsoft Christopher
Neural clip. The generator blocks network synthesis, does not load Kokoro or
play audio, and does not change the selected voice/settings. Historical files
in `christopher_metallic_audition/` remain intact; regenerated baseline PCM and
original Christopher PCM both match those archived WAVs exactly.

The new files are in `christopher_ultron_065_audition/`:

| WAV | Duration | Main pitch | Growl mix | Bass energy, 40-180 Hz | Peak |
| --- | --- | --- | --- | --- | --- |
| [1. Current Christopher 0.5x](christopher_ultron_065_audition/01_christopher_current_05x.wav) | 8.640 s | -5 semitones | 18% | 57.8% | -4.08 dBFS |
| [2. Christopher 0.65x, speed only](christopher_ultron_065_audition/02_christopher_speed_only_065x.wav) | 6.646 s | -5 semitones | 18% | 54.7% | -2.98 dBFS |
| [3. Christopher 0.65x, heavier ULTRON](christopher_ultron_065_audition/03_christopher_ultron_065x.wav) | 6.646 s | -6 semitones | 24% | 64.3% | -3.17 dBFS |

The new pace is 30% faster than 0.5x, with a 23.1% shorter duration. Comparing
2 and 3 isolates the DSP changes at identical speed. The heavier version raises
40-90 Hz energy from 18.1% to 26.0% and reduces the 180-500 Hz share from 25.6%
to 19.3%. These are spectral power shares, not absolute loudness or listening
scores. Overall RMS is -18.64 / -18.90 dBFS for 2 / 3, so the heavier balance
does not come from simply increasing the overall level. All three have zero
clipped samples. [report.json](christopher_ultron_065_audition/report.json)
records exact settings, source/PCM hashes, render times and measurements.

Only `deep_vocal_metallic` uses the Christopher-specific chain in
`core/voice_profile_audio.py`, configured by `core/voice_profiles.py`. It starts
from decoded Microsoft speech rather than reprocessing the legacy wet mix.
Main pitch and parallel growl (-12 semitones from the source) use independent
formant-preserving stretches. Speed does not alter the requested pitch.
Overlapping windows blend pitch boundaries; EQ/compressor histories remain
continuous across transport packets. Cumulative sample positions keep 0.65x
duration correct to the nearest sample without accumulating hop rounding errors.

The refinement uses an 85 Hz / +5 dB low shelf and 155 Hz / +2.5 dB resonance,
with a 350 Hz / -4 dB cut to control mud. The 2.5 kHz cut is relaxed to -1.5 dB
to support articulation; a 6.5 kHz / -5 dB shelf darkens the upper register.
Growl mix increases from 18% to 24%; its octave pitch and compensated 12 dB
drive remain unchanged. Saturation increases from 8 dB / 11% to 9.5 dB / 14%,
with output gain compensation. Compression remains -18 dB / 4:1 with 5 ms
attack and 120 ms release. Room size is 0.29 with 0.58 damping; the close
10% wet / 90% dry balance is retained. Smooth peak protection retains -1 dBFS
headroom, and a five-millisecond final fade ends the room tail without
extending the stretched duration. Effect state is private to each utterance.

The intended character is a darker, heavier mechanical voice with a restrained
undertone and close room depth. Listening is still needed to judge growl,
pronunciation, fluidity, comfort and the desired cinematic personality. No
subjective listening review or live microphone conversation is claimed. These
samples cover one greeting; energy measurements alone cannot establish speech
intelligibility. When comparing, keep playback volume fixed and listen for
consonant clarity, bass masking, window seams and room distance.

This profile sends identical processed PCM to the speaker, avatar audio
analysis and echo reference, preserving their timing. Tests cover independent
pitch layers, explicit formant preservation, 0.65x duration, output headroom,
packet invariance, isolation from the legacy wet mix, interruption, settings
persistence and the real receive/playback route with a captured speaker writer.
Run `python -m unittest discover -s tests -v` for the regression suite.

