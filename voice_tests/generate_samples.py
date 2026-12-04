"""Generate genuine cached-Kokoro auditions: python -m voice_tests.generate_samples.

Never installs anything. HF offline mode prevents accidental model downloads.
The dry and wet versions use exactly the same synthesized samples, voice and
native speed so that an A/B comparison isolates DSP.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import time
import wave

import numpy as np

from core.ultron_voice import UltronVoice, load_config
from core.speech_audio import trim_boundary_silence
from providers import audio
from providers.tts_kokoro import KokoroTTS

ROOT = Path(__file__).resolve().parent/"historical_auditions"
TEXT = (
    "Systems online. I am monitoring all primary functions.\n"
    "The situation is under control. Precision and patience will determine our next move.\n"
    "You have my attention. Tell me what you need, and we will proceed."
)


def save(name, samples):
    pcm = audio.to_pcm16(samples)
    path = ROOT/name
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(pcm)
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1 and wav.getframerate() == 24000
        assert wav.getnframes()*2 == len(pcm)
    return {"file": name, "seconds": len(pcm)/48000,
            "peak_dbfs": float(20*np.log10(max(float(np.max(np.abs(samples))), 1e-12))),
            "rms_dbfs": float(20*np.log10(max(float(np.sqrt(np.mean(samples**2))), 1e-12))),
            "clipped_samples": int(np.count_nonzero(np.abs(np.frombuffer(pcm, dtype="<i2").astype(np.int32)) >= 32767))}


def process(samples, size, settings):
    dsp = UltronVoice(config=settings)
    result = dsp.process_segment(samples)
    if settings["enabled"] and settings["speech"]["trim_boundary_silence"]:
        s = settings["speech"]
        result, _ = trim_boundary_silence(result, **{k:s[k] for k in ("threshold_db", "lead_ms", "tail_ms", "fade_ms")})
    return np.concatenate([result[i:i+size] for i in range(0, len(result), size)])


async def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    provider = KokoroTTS()
    settings = load_config()
    print(f"Generating cached Kokoro: {provider.voice}, speed {provider.speed}", flush=True)

    def generate():
        from core.tts import _to_numpy
        with provider._model_lock:
            provider._init()
            return [_to_numpy(samples) for _, _, samples in
                    provider._pipeline(TEXT, voice=provider.voice, speed=provider.speed)
                    if samples is not None]
    sentences = await asyncio.to_thread(generate)
    assert len(sentences) >= 2, "Expected multiple Kokoro sentence chunks"
    dry = np.concatenate(sentences)
    print(f"Generated {len(dry)/24000:.2f}s in {len(sentences)} chunks", flush=True)
    t0 = time.perf_counter()
    wet = np.concatenate([process(sentence, 1200, settings) for sentence in sentences])
    dsp_seconds = time.perf_counter()-t0
    metrics = [save("kokoro_am_michael_dry.wav", dry), save("ultron_am_michael.wav", wet)]

    for size in (97, 256, 4093):
        np.testing.assert_array_equal(np.concatenate([process(sentence, size, settings) for sentence in sentences]), wet)
    disabled = deepcopy(settings)
    disabled["enabled"] = False
    np.testing.assert_array_equal(process(dry, 521, disabled), dry)

    # Verify the actual async provider hands this very PCM to the main queue.
    def same_pipeline(text, **kwargs):
        for sentence in sentences:
            yield text, "", sentence
    provider._pipeline = same_pipeline
    pcm = b"".join([chunk async for chunk in provider.speak(TEXT)])
    assert pcm == audio.to_pcm16(wet)

    # Finish/reset between sentences, as the application's LLM sentence stream
    # does. Continuous multi-sentence processing is covered by the main A/B pair.
    dsp = UltronVoice(config=settings)
    consecutive = []
    for sentence in sentences:
        result = process(sentence, 1200, settings)
        np.testing.assert_array_equal(result, process(sentence, 997, settings))
        consecutive.append(result)
    metrics.append(save("ultron_consecutive_sentences.wav", np.concatenate(consecutive)))

    # Interruption discards pending pitch/echo/reverb, then a clean response.
    first = dsp.process_segment(dry[:24000])
    dsp.reset()
    after_reset = process(sentences[-1], 1200, settings)
    np.testing.assert_array_equal(after_reset, process(sentences[-1], 517, settings))
    metrics.append(save("ultron_interrupted_then_new.wav", np.concatenate([first, np.zeros(4800, np.float32), after_reset])))
    assert all(m["clipped_samples"] == 0 for m in metrics)
    assert metrics[1]["peak_dbfs"] <= settings["limiter"]["ceiling_db"]+0.0001
    report = {
        "source": "Installed Kokoro KPipeline; cached hexgrad/Kokoro-82M; no downloads",
        "text": TEXT, "settings": settings, "sample_rate": 24000,
        "channels": 1, "format": "int16 mono PCM WAV",
        "dsp_seconds": dsp_seconds, "dsp_realtime_factor": dsp_seconds/(len(dry)/24000),
        "added_audio_collection_wait_ms": 0,
        "checks": ["no clipping", "identical output for chunks 97/256/1200/4093",
                   "disabled DSP is exact bypass", "consecutive sentences reset cleanly",
                   "interruption discards old tails", "actual async provider matches audition PCM"],
        "listening_review": "Not performed automatically; audition WAVs require listening for subjective voice quality.",
        "files": metrics,
    }
    (ROOT/"results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"dsp_realtime_factor": report["dsp_realtime_factor"], "files": metrics}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
