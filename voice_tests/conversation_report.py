"""Summarize measured conversation benchmark artifacts without more inference."""
import json
from pathlib import Path
import wave

import numpy as np

ROOT = Path(__file__).resolve().parent/"conversation"


def pauses(path):
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)/32768
    energy = np.array([np.sqrt(np.mean(x[i:i+240]**2)) for i in range(0, len(x), 240)])
    quiet = energy < 10**(-50/20)
    runs, start = [], None
    for i, silent in enumerate(quiet):
        if silent and start is None:
            start = i
        elif not silent and start is not None:
            if start > 0 and i-start >= 20:
                runs.append({"start_seconds": start/100, "duration_ms": (i-start)*10})
            start = None
    return runs


def main():
    before = json.loads((ROOT/"before_results.json").read_text())["results"]
    after = json.loads((ROOT/"after_results.json").read_text())["results"]
    speeds = json.loads((ROOT/"speeds_results.json").read_text())
    rows, comparisons = [], {}
    for name in before:
        a, b = before[name], after[name]
        comparisons[name] = {
            "before_first_pcm_ms": a["first_pcm_ms"], "after_first_pcm_ms": b["first_pcm_ms"],
            "before_estimated_first_speech_ms": a["estimated_first_speech_ms"],
            "after_estimated_first_speech_ms": b["estimated_first_speech_ms"],
            "before_phrase_count": len(a["phrases"]), "after_phrase_count": len(b["phrases"]),
            "after_cache_used": len(b["stages"]) < len(b["phrases"]),
            "before_internal_quiet_intervals": pauses(ROOT/f"before_{name}.wav"),
            "after_internal_quiet_intervals": pauses(ROOT/f"after_{name}.wav"),
            "before_estimated_completion_ms": a["first_pcm_ms"]+a["audio"]["seconds"]*1000+sum(a["estimated_playout_underflows_ms"]),
            "after_estimated_completion_ms": b["first_pcm_ms"]+b["audio"]["seconds"]*1000+sum(b["estimated_playout_underflows_ms"]),
        }
        rows.append(f"| {name} | {a['first_pcm_ms']/1000:.3f} s | {b['first_pcm_ms']/1000:.3f} s | {len(a['phrases'])} -> {len(b['phrases'])} | {'yes' if comparisons[name]['after_cache_used'] else 'no'} |")
    speed_rows, pronunciation = [], []
    for speed in ("0.85", "0.90", "0.95"):
        r = speeds["results"][speed+"_2"]
        speed_rows.append(f"| {speed} | {r['audio']['seconds']:.3f} s | {12*60/r['audio']['seconds']:.1f} | {r['audio']['clipped_samples']} |")
    for i, text in enumerate(speeds["source_texts"]):
        r = speeds["results"][f"0.90_{i+1}"]
        phonemes = [p for stage in r["stages"] for p in stage["phonemes"]]
        pronunciation.append({"text": text, "phrases": r["phrases"], "phonemes": phonemes,
                              "one_synthesis_phrase": r["phrases"] == [text],
                              "phonemes_nonempty": all(p.strip() for p in phonemes),
                              "clipped_samples": r["audio"]["clipped_samples"]})
    summary = {"comparisons": comparisons, "selected_speed": 0.90, "selection": "User selected 0.90 after speed auditions were made available",
               "pronunciation": pronunciation, "physical_audibility_measured": False,
               "listening_by_assistant": False, "rapid_repeat_first_pcm_ms": after["rapid_repeat"]["first_pcm_ms"]}
    (ROOT/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = """# Conversation latency, pace and pronunciation results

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
"""+"\n".join(rows)+f"""

Rapid repeated response: **{after['rapid_repeat']['first_pcm_ms']:.1f} ms** from the
bounded in-memory PCM cache. Uncached cases still pay CPU model inference time.

The World Cup first PCM is later because it now contains the complete sentence,
rather than an incoherent fragment. This tradeoff is intentional and is not
reported as a startup improvement. Its full clip is {before['world_cup']['audio']['seconds']:.3f}
-> {after['world_cup']['audio']['seconds']:.3f} seconds, and estimated response
completion is {comparisons['world_cup']['before_estimated_completion_ms']/1000:.2f}
-> {comparisons['world_cup']['after_estimated_completion_ms']/1000:.2f} seconds.
Estimated underflows: {before['world_cup']['estimated_playout_underflows_ms']} ms before;
{after['world_cup']['estimated_playout_underflows_ms']} ms after. Speaker timing is
modeled at 24 kHz, not measured acoustically.

## Native speed auditions, same DSP and 24 kHz output

| Kokoro speed | World Cup sentence duration | Approx. words/minute | Clipped samples |
| --- | --- | --- | --- |
"""+"\n".join(speed_rows)+"""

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
"""
    (ROOT/"report.md").write_text(text, encoding="utf-8")
    print(json.dumps({"comparisons": comparisons, "speed":0.90}, indent=2))


if __name__ == "__main__":
    main()
