"""Compare genuine Michael synthesis with the recovered source and saved WAV.

Run: python -m voice_tests.compare_recovered_voice. No downloads or playback.
"""
import asyncio
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import time
import wave

import numpy as np

from core.ultron_voice import UltronVoice
from providers import audio
from providers.tts_kokoro import KokoroTTS
from providers.base import Msg
from providers.engine_gemini_ultron import GeminiUltronSession

ROOT = Path(__file__).resolve().parent/"recovered"
TEXT = "Hey. My name is Ultron. And I am the security system for your house."


def write(name, samples):
    pcm = audio.to_pcm16(samples)
    with wave.open(str(ROOT/name), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes(pcm)


def comparison(a, b):
    n = min(len(a), len(b))
    return {"samples_a": len(a), "samples_b": len(b),
            "same_length": len(a) == len(b),
            "max_absolute_difference_over_shared_length": float(np.max(np.abs(a[:n]-b[:n]))),
            "rmse_over_shared_length": float(np.sqrt(np.mean((a[:n]-b[:n])**2))),
            "correlation_over_shared_length": float(np.corrcoef(a[:n], b[:n])[0, 1])}


async def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    spec = importlib.util.spec_from_file_location("historical_original", ROOT/"ultron_voice_original.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    tts = KokoroTTS()
    # This audit reproduces the historical 0.75 synthesis, independently of
    # the user-selected conversational speed (now 0.90).
    tts.speed = tts.settings["speed"] = 0.75
    tts.settings["speech"]["trim_boundary_silence"] = False
    print("Generating historical prompt with cached am_michael at speed 0.75...", flush=True)
    def generate():
        from core.tts import _to_numpy
        tts._init()
        t0 = time.perf_counter()
        sources = [_to_numpy(x).copy() for _, _, x in tts._pipeline(TEXT, voice=tts.voice, speed=tts.speed) if x is not None]
        return sources, time.perf_counter()-t0
    sources, synthesis_time = await asyncio.to_thread(generate)
    current = UltronVoice(config=tts.settings)
    old_outputs, new_outputs, timings = [], [], []
    for source in sources:
        t0 = time.perf_counter()
        expected = original.apply_ultron_processing(source, 24000)
        reference_time = time.perf_counter()-t0
        t0 = time.perf_counter()
        actual = current.process_segment(source)
        elapsed = time.perf_counter()-t0
        np.testing.assert_array_equal(actual, expected)
        old_outputs.append(expected); new_outputs.append(actual)
        timings.append({"audio_seconds": len(source)/24000,
                        "original_dsp_seconds": reference_time, "current_dsp_seconds": elapsed})
    dry = np.concatenate(sources)
    old, new = np.concatenate(old_outputs), np.concatenate(new_outputs)
    write("michael_dry_075.wav", dry)
    write("regenerated_original.wav", old)
    write("current_recovered.wav", new)
    # A separate, explicitly different variant uses Rubber Band's formant lock.
    enhanced = deepcopy(tts.settings)
    enhanced["pitch"]["preserve_formants"] = True
    formant_voice = UltronVoice(config=enhanced)
    formant = np.concatenate([formant_voice.process_segment(x) for x in sources])
    write("formants_preserved_variant.wav", formant)
    with wave.open(str(ROOT/"historical_reference.wav")) as w:
        saved = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32)/32768
    # Old test_ultron.py overwrote its filename on every yielded Kokoro chunk;
    # its saved file therefore corresponds to the LAST yielded chunk.
    regenerated_saved = audio.to_float32(audio.to_pcm16(new_outputs[-1]))
    saved_comparison = comparison(saved, regenerated_saved)
    # Also measure spectral envelope similarity independently of exact phase.
    def spectrum(x):
        n = 2048
        frames = [np.abs(np.fft.rfft(x[i:i+n]*np.hanning(n)))
                  for i in range(0, max(1, len(x)-n), 512) if len(x[i:i+n]) == n]
        return np.log10(np.maximum(np.mean(frames, axis=0), 1e-8))
    saved_comparison["mean_log_spectrum_correlation"] = float(np.corrcoef(spectrum(saved), spectrum(regenerated_saved))[0, 1])
    assert np.isfinite(new).all() and np.max(np.abs(new)) <= 0.980001

    # Verify the actual provider uses the recovered renderer before slicing PCM.
    real_pipeline = tts._pipeline
    def replay(text, **kwargs):
        assert kwargs == {"voice": "am_michael", "speed": 0.75}
        for source in sources:
            yield text, "", source
    tts._pipeline = replay
    routed = b"".join([pcm async for pcm in tts.speak(TEXT)])
    assert routed == audio.to_pcm16(new)
    tts._pipeline = real_pipeline
    t0 = time.perf_counter()
    await tts.warmup()
    worker_warmup_seconds = time.perf_counter()-t0

    # A genuine warm-model first-phrase latency measurement. The replay source
    # deliberately withholds turn_end until actual synthesized PCM arrives;
    # this verifies streaming does not accidentally depend on that boundary.
    release_end = asyncio.Event()
    timing = {"phrase": "Systems online.", "live_network": False, "model_already_loaded": True}
    timing["persistent_worker_warmup_seconds"] = worker_warmup_seconds
    class LiveGate:
        sent = False
        async def receive(self):
            if self.sent:
                await asyncio.Event().wait()
            self.sent = True
            timing["first_text_at"] = time.perf_counter()
            yield Msg.said(timing["phrase"])
            await release_end.wait()
            timing["live_turn_end_at"] = time.perf_counter()
            yield Msg.turn_end()
    bridge = GeminiUltronSession(LiveGate(), tts, log=lambda text: None)
    lag, running = [], True
    async def heartbeat():
        while running:
            t0 = time.perf_counter()
            await asyncio.sleep(0.01)
            lag.append(max(0, time.perf_counter()-t0-0.01))
    beat = asyncio.create_task(heartbeat())
    try:
        async with asyncio.timeout(30):
            async for event in bridge.receive():
                if event.data and "first_pcm_at" not in timing:
                    timing["first_pcm_at"] = time.perf_counter()
                    timing["pcm_before_live_turn_end"] = "live_turn_end_at" not in timing
                    release_end.set()
    finally:
        running = False
        await beat
        await bridge.close()
    timing["text_to_first_pcm_ms"] = (timing["first_pcm_at"]-timing["first_text_at"])*1000
    timing["max_event_loop_lag_ms"] = max(lag, default=0)*1000
    assert timing["pcm_before_live_turn_end"]
    report = {
        "status": "Recovered implementation reproduced exactly on identical newly generated Kokoro input; saved historical reference compared below",
        "source_manifest": "manifest.json", "text": TEXT,
        "voice": tts.voice, "speed": tts.speed, "rate": 24000,
        "pitch": tts.settings["pitch"], "growl": tts.settings["growl"],
        "current_vs_recovered_source_same_input": comparison(new, old),
        "saved_reference_vs_regenerated_last_chunk": saved_comparison,
        "actual_provider_pcm_matches_recovered_source": True,
        "synthesis_seconds": synthesis_time, "segments": timings,
        "dsp_realtime_factor": sum(t["current_dsp_seconds"] for t in timings)/(len(dry)/24000),
        "clipped_samples": int(np.count_nonzero(np.abs(new) >= 1)),
        "latency": timing,
        "notes": ["No subjective listening or live microphone/network session performed",
                  "Saved-reference waveform can differ across Kokoro/PyTorch/Rubber Band builds and stochastic inference",
                  "Original PitchShift does not expose formant locking; exact historical default retains that behavior",
                  "formants_preserved_variant.wav explicitly changes the pitch engine mode and is not the exact historical reference",
                  "Current provider processes each already-generated native Kokoro segment, then slices PCM; no added whole-response audio buffer"],
    }
    (ROOT/"comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest_path = ROOT/"manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "Recovered original chain and saved WAV compared; see comparison.json"
    manifest["comparison"] = "comparison.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
