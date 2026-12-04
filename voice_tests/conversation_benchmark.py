"""Reproducible before/after Live-transcript replay and genuine Kokoro auditions.

python -m voice_tests.conversation_benchmark before
python -m voice_tests.conversation_benchmark after
python -m voice_tests.conversation_benchmark speeds

No network, microphone or physical speaker. Arrival/playout gaps are estimated
from real PCM production times at a simulated 24 kHz speaker, never called heard.
"""
import asyncio
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import wave
from unittest.mock import patch

import numpy as np

from core.ultron_voice import UltronVoice
from providers.base import Msg

ROOT = Path(__file__).resolve().parent/"conversation"
PRONUNCIATION = [
    "World Cup",
    "Tickets for the World Cup final are expected to be quite costly.",
    "Artificial intelligence is changing the way we interact with technology.",
    "The system is operating normally.",
    "I will take care of that immediately.",
]
CASES = {
    "short": [(0, PRONUNCIATION[3])],
    "world_cup": [(0, "Tickets for the World"), (.25, " Cup final are expected to be"), (.25, " quite costly.")],
    "multiple": [(0, "The system is operating normally."), (.25, " I will take care of that immediately.")],
    "long": [(0, "Artificial intelligence is changing the way we interact with technology. "),
             (.25, "It can process complex information, "), (.25, "but context and careful reasoning remain essential. "),
             (.25, "I will explain the next steps clearly, "), (.25, "and we can review the results together.")],
}


def snapshot_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT/"before"/filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_wav(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes(pcm)


def audio_stats(pcm):
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float64)/32768
    frame = 240
    energy = np.array([np.sqrt(np.mean(x[i:i+frame]**2)) for i in range(0, len(x), frame)])
    audible = np.flatnonzero(energy > 10**(-50/20))
    return {"seconds": len(x)/24000, "peak_dbfs": float(20*np.log10(max(np.max(np.abs(x)), 1e-12))),
            "leading_quiet_ms": float(audible[0]*10) if len(audible) else len(x)/24,
            "trailing_quiet_ms": float(max(0, len(energy)-audible[-1]-1)*10) if len(audible) else len(x)/24,
            "clipped_samples": int(np.count_nonzero(np.abs(x) >= 1))}


async def main(phase):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ROOT.mkdir(exist_ok=True)
    if phase == "before":
        base = snapshot_module("providers._benchmark_before_tts", "tts_kokoro.py").KokoroTTS
        bridge_class = snapshot_module("providers._benchmark_before_bridge", "engine_gemini_ultron.py").GeminiUltronSession
    else:
        from providers.tts_kokoro import KokoroTTS as base
        from providers.engine_gemini_ultron import GeminiUltronSession as bridge_class

    class ObservedTTS(base):
        def __init__(self):
            super().__init__()
            self.records = []
            self.active_record = None
        def _generate(self, text):
            rec = {"text": text, "synthesis_start": time.perf_counter(), "speed": self.speed, "phonemes": []}
            self.records.append(rec)
            self.active_record = rec
            for result in super()._generate(text):
                rec["synthesis_end"] = time.perf_counter()
                rec["phonemes"].append(result[1])
                yield result
    tts = ObservedTTS()
    if phase == "before":
        tts.settings = json.loads((ROOT/"before/ultron_voice.json").read_text())
        tts.speed = tts.settings["speed"]
    print(f"Warming Michael for {phase} benchmark...", flush=True)
    await tts.warmup()
    tts.records.clear()
    original_dsp = UltronVoice.process_segment
    def dsp_observer(dsp, samples):
        rec = tts.active_record
        rec.setdefault("dsp", []).append({"start": time.perf_counter()})
        result = original_dsp(dsp, samples)
        rec["dsp"][-1]["end"] = time.perf_counter()
        return result

    async def case(name, chunks):
        tts.records.clear()
        origin = time.perf_counter()
        received, phrases = [], []
        class Replay:
            sent = False
            async def receive(self):
                if self.sent:
                    await asyncio.Event().wait()
                self.sent = True
                yield Msg(data=b"native-audio-never-played")
                for delay, text in chunks:
                    await asyncio.sleep(delay)
                    yield Msg.said(text)
                await asyncio.sleep(.05)
                yield Msg.turn_end()
        bridge = bridge_class(Replay(), tts, log=lambda _: None)
        try:
            async with asyncio.timeout(120):
                async for event in bridge.receive():
                    if event.server_content and event.server_content.output_transcription:
                        phrases.append(event.server_content.output_transcription.text)
                    if event.data:
                        received.append((time.perf_counter()-origin, event.data))
        finally:
            await bridge.close()
        pcm = b"".join(p for _, p in received)
        save_wav(ROOT/f"{phase}_{name}.wav", pcm)
        cursor, gaps = received[0][0], []
        for arrival, piece in received:
            if arrival > cursor:
                gaps.append((arrival-cursor)*1000)
            cursor = max(cursor, arrival)+len(piece)/48000
        records = deepcopy(tts.records)
        for record in records:
            for k in ("synthesis_start", "synthesis_end"):
                record[k] -= origin
            for d in record.get("dsp", []):
                d["start"] -= origin; d["end"] -= origin
        result = {"phrases": phrases, "first_pcm_ms": received[0][0]*1000,
                  "repeat_cache_hit": not bool(records),
                  "estimated_first_speech_ms": received[0][0]*1000+audio_stats(pcm)["leading_quiet_ms"],
                  "estimated_playout_underflows_ms": gaps,
                  "audio": audio_stats(pcm), "stages": records}
        print(json.dumps({"case":name,"speed":tts.speed,"first_pcm_ms":result["first_pcm_ms"],"phrases":phrases}), flush=True)
        return result

    results = {}
    with patch.object(UltronVoice, "process_segment", dsp_observer):
        if phase == "speeds":
            for speed in (0.85, 0.90, 0.95):
                tts.speed = speed
                tts.settings["speed"] = speed
                for i, text in enumerate(PRONUNCIATION):
                    results[f"{speed:.2f}_{i+1}"] = await case(f"{speed:.2f}_{i+1}", [(0, text)])
        else:
            cases = dict(CASES)
            if phase == "after":
                cases["rapid_repeat"] = [(0, PRONUNCIATION[3])]
            for name, chunks in cases.items():
                results[name] = await case(name, chunks)
    report = {"phase":phase,"live_network":False,"physical_speaker":False,
              "listening_review":"Not available in this tool session; WAVs require human audition.",
              "source_texts":PRONUNCIATION,"results":results}
    (ROOT/f"{phase}_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {phase} WAVs and results in {ROOT}", flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv)>1 else "after"))
