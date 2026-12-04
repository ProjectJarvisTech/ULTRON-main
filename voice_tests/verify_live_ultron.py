"""Offline runtime audition: python -m voice_tests.verify_live_ultron.

Replay SDK-shaped Live transcript/native-audio events through the new bridge.
Kokoro inference and ULTRON DSP are real, using only cached installed models.
Compare routed PCM with independently processed source samples. No Live network
connection, microphone or physical speaker is used in this reproducible check.
"""
import asyncio
import json
import os
from pathlib import Path
import wave

import numpy as np
from google.genai import types

from core.ultron_voice import UltronVoice
from core.speech_audio import trim_boundary_silence
from providers import audio
from providers.engine_gemini_ultron import GeminiUltronSession
from providers.tts_kokoro import KokoroTTS

ROOT = Path(__file__).resolve().parent
TEXT = "Systems online. I am speaking through the Ultron voice processor."


async def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tts = KokoroTTS()
    print("Loading installed cached Kokoro for runtime route verification...", flush=True)
    await tts.warmup()
    pipeline = tts._pipeline
    sources, calls = [], []
    def capture(text, **kwargs):
        from core.tts import _to_numpy
        calls.append({"text": text, **kwargs})
        for result in pipeline(text, **kwargs):
            _, _, samples = result
            if samples is not None:
                sources.append(_to_numpy(samples).copy())
            yield result
    tts._pipeline = capture
    # Real SDK events exercise its computed .data property, not just Msg mocks.
    native_pcm = np.full(1200, 12000, dtype="<i2").tobytes()
    event = types.LiveServerMessage(server_content=types.LiveServerContent(
        model_turn=types.Content(parts=[types.Part(inline_data=types.Blob(
            data=native_pcm, mime_type="audio/pcm;rate=24000"))]),
        output_transcription=types.Transcription(text=TEXT)))
    end = types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True))
    class Replay:
        def __init__(self):
            self.sent = False
        async def receive(self):
            if self.sent:
                await asyncio.Event().wait()
            self.sent = True
            yield event
            yield end
    bridge = GeminiUltronSession(Replay(), tts)
    try:
        events = [msg async for msg in bridge.receive()]
    finally:
        await bridge.close()
    pcm = b"".join(msg.data or b"" for msg in events)
    assert calls and all(c["voice"] == "am_michael" for c in calls)
    assert tts.settings["enabled"], "Enable DSP for this verification"
    # Each bridge sentence is a separate provider utterance. Match the same
    # per-utterance source/DSP resets using captured genuine model samples.
    expected = []
    # Kokoro generated one chunk per short sentence in this fixed audition.
    assert len(sources) == len(calls), "Audition expects one short Kokoro chunk per call"
    for source in sources:
        dsp = UltronVoice(config=tts.settings)
        result = dsp.process_segment(source)
        if tts.settings["speech"]["trim_boundary_silence"]:
            s = tts.settings["speech"]
            result, _ = trim_boundary_silence(result, **{k:s[k] for k in ("threshold_db", "lead_ms", "tail_ms", "fade_ms")})
        expected.append(result)
    expected_pcm = audio.to_pcm16(np.concatenate(expected))
    assert pcm == expected_pcm, "Bridge output did not match real ULTRON DSP"
    assert pcm != audio.to_pcm16(np.concatenate(sources)), "DSP did not alter dry Kokoro"
    assert pcm != native_pcm, "Native Gemini audio reached the output"
    assert events[-1].server_content.turn_complete
    path = ROOT/"gemini_ultron_routed.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(pcm)
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)/32767
    report = {
        "test": "Replayed Live SDK transcript -> real cached Kokoro -> real ULTRON DSP -> playback PCM",
        "live_network_connection": False, "physical_playback": False,
        "text": TEXT, "kokoro_calls": calls, "dsp_enabled": tts.settings["enabled"],
        "output_matches_independent_dsp": pcm == expected_pcm,
        "native_audio_suppressed": True, "wav": path.name,
        "rate": 24000, "format": "int16 mono", "seconds": len(pcm)/48000,
        "peak_dbfs": float(20*np.log10(max(np.max(np.abs(samples)), 1e-12))),
        "clipped_samples": int(np.count_nonzero(np.abs(samples) >= 1)),
    }
    (ROOT/"gemini_ultron_route_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
