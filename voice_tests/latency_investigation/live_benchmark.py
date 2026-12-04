"""Actual Gemini Live -> uncached Kokoro -> ULTRON -> selected speaker.

python -m voice_tests.latency_investigation.live_benchmark before
python -m voice_tests.latency_investigation.live_benchmark after
python -m voice_tests.latency_investigation.live_benchmark replay_before
python -m voice_tests.latency_investigation.live_benchmark replay_after

Uses the existing main.py session opener, saved Gemini key/model and selected
output device. Never changes stored settings. Replay uses the exact transcript
deltas/timing captured by the BEFORE real Live run; model inference remains real.
"""
import ast
import asyncio
from contextlib import asynccontextmanager
import json
import importlib.util
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import wave

import numpy as np
import sounddevice as sd
from google import genai
from google.genai import types

from core import gemini, audio_devices
from core.speech_trace import SpeechTrace
from memory import config_manager as cm
from providers.base import Msg, ServerContent, Transcription
from providers.engine_gemini_ultron import GeminiUltronSession
from providers.tts_kokoro import KokoroTTS

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
PROMPT = "Say exactly these two sentences, without a preamble: The system is operating normally. I will take care of that immediately."


def session_host():
    # Execute the real application methods without creating another Qt app.
    module = ast.parse((REPO/"main.py").read_text(encoding="utf-8"))
    cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == "UltronLive")
    cls.body = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name in ("_engine_mode", "_open_session")]
    scope = {"genai":genai,"asynccontextmanager":asynccontextmanager,"_get_api_key":cm.get_gemini_key}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(REPO/"main.py"), "exec"), scope)
    host = scope["UltronLive"]()
    host._engine_caps = None
    host._enhanced_live = False
    host._ultron_voice = "kokoro"  # This benchmark measures the original Kokoro route.
    host.ui = SimpleNamespace(write_log=lambda text: print(text, flush=True))
    host.interrupt = lambda: host._engine.interrupt() if host._engine is not None else None
    return host


@asynccontextmanager
async def replay_session(phase):
    records = json.loads((ROOT/"before_source.json").read_text())
    class Replay:
        sent = False
        async def receive(self):
            if self.sent:
                await asyncio.Event().wait()
            self.sent = True
            start = time.perf_counter()
            for record in records:
                await asyncio.sleep(max(0, record["elapsed_ms"]/1000-(time.perf_counter()-start)))
                sc = ServerContent(turn_complete=record["turn_complete"],
                    output_transcription=Transcription(record["text"]) if record["text"] else None)
                yield Msg(data=b"native" if record["native_audio"] else None, server_content=sc)
    tts_class, bridge_class = KokoroTTS, GeminiUltronSession
    if phase.startswith("replay_before"):
        def snapshot(name, filename):
            spec = importlib.util.spec_from_file_location("providers."+name, ROOT/"before"/filename)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        tts_class = snapshot("_before_tts", "tts_kokoro.py").KokoroTTS
        bridge_class = snapshot("_before_bridge", "engine_gemini_ultron.py").GeminiUltronSession
    tts = tts_class()
    if phase.startswith("replay_before"):
        tts.settings["latency"]["parallel_dsp"] = False
    tts.settings["speech"]["cache_entries"] = 0
    await tts.warmup()
    bridge = bridge_class(Replay(), tts)
    try:
        yield bridge
    finally:
        await bridge.close()


async def main(phase):
    if phase not in ("before", "after", "replay_before", "replay_after", "live_check"):
        raise ValueError("Choose after, live_check, replay_before or replay_after.")
    if phase == "before" and (ROOT/"before.json").exists():
        raise RuntimeError("The original Live baseline is retained. Use after or live_check for a new capture.")
    if cm.get_provider_mode() != "gemini_ultron":
        raise RuntimeError("Select GEMINI + ULTRON before running this benchmark; no setting was changed.")
    if not cm.get_gemini_key():
        raise RuntimeError("The saved Gemini Live API key is missing.")
    model = gemini.live_model()
    host = session_host()
    config = types.LiveConnectConfig(response_modalities=["AUDIO"], output_audio_transcription={},
        input_audio_transcription={}, system_instruction="Read the user's requested text exactly. Do not add any other words.")
    context = replay_session(phase) if phase.startswith("replay") else host._open_session(model, config)
    source, pcm, phrases, traces = [], [], [], {}
    try:
        async with context as bridge:
            bridge.tts.settings["speech"]["cache_entries"] = 0
            bridge.tts._cache.clear()
            if not phase.startswith("replay"):
                receive = bridge.live.receive
                origin = None
                async def capture():
                    nonlocal origin
                    async for response in receive():
                        now = time.perf_counter()
                        if origin is None:
                            origin = now
                        sc = response.server_content
                        source.append({"elapsed_ms":(now-origin)*1000,
                            "native_audio": bool(response.data),
                            "text": sc.output_transcription.text if sc and sc.output_transcription else "",
                            "turn_complete": bool(sc and sc.turn_complete)})
                        yield response
                bridge.live.receive = capture
            name = cm.get_output_device()
            device = audio_devices.resolve(name, "output")
            stream = sd.RawOutputStream(samplerate=24000, channels=1, dtype="int16", blocksize=1024, device=device)
            stream.start()
            queue = asyncio.Queue()
            async def play():
                while True:
                    piece = await queue.get()
                    if piece is None:
                        return
                    trace = piece.trace
                    trace.playback(piece.segment, len(piece)//2, 24000)
                    def write_pcm():
                        trace.mark("speaker_write_call", segment=piece.segment, physical_audibility_measured=False)
                        stream.write(piece)
                    await asyncio.to_thread(write_pcm)
                    trace.mark("speaker_write_returned", segment=piece.segment, physical_audibility_measured=False)
            player = asyncio.create_task(play())
            try:
                if not phase.startswith("replay"):
                    await bridge.send_client_content(turns={"role":"user","parts":[{"text":PROMPT}]}, turn_complete=True)
                async with asyncio.timeout(120):
                    async for event in bridge.receive():
                        if event.server_content and event.server_content.output_transcription:
                            phrases.append(event.server_content.output_transcription.text)
                        if event.data:
                            data = event.data
                            trace = data.trace
                            traces[trace.id] = trace
                            trace.mark("playback_queue_submit", segment=data.segment, frames=len(data)//2)
                            pcm.append(bytes(data))
                            await queue.put(data)
                await queue.put(None)
                await player
            finally:
                if not player.done():
                    player.cancel()
                    await asyncio.gather(player, return_exceptions=True)
                stream.stop(); stream.close()
            results = [{"id":trace.id,"events":trace.events,"summary":trace.first_phrase_summary()}
                       for trace in traces.values()]
            assert results and all(not r["summary"]["cached_audio"] for r in results)
            assert any(e["stage"]=="kokoro_synthesis_end" and e.get("has_audio") for r in results for e in r["events"])
            report = {"phase":phase,"actual_live_connection":not phase.startswith("replay"),
                "real_kokoro_inference":True,"pcm_cache_disabled":True,"physical_speaker_write":True,
                "physical_acoustic_onset_measured":False,"model":model,"prompt":PROMPT,
                "voice":bridge.tts.voice,"speed":bridge.tts.speed,"phrases":phrases,"responses":results}
            report["cpu_prepacked"] = getattr(bridge.tts, "_cpu_prepacked", False)
            report["latency_settings"] = bridge.tts.settings["latency"]
            (ROOT/f"{phase}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if source:
                (ROOT/f"{phase}_source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
            with wave.open(str(ROOT/f"{phase}.wav"),"wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(b"".join(pcm))
            print(json.dumps({"phase":phase,"phrases":phrases,"first_phrase":results[0]["summary"]},indent=2),flush=True)
    finally:
        # Never print a credential, including inside an error message.
        pass


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        asyncio.run(main(sys.argv[1] if len(sys.argv)>1 else "before"))
    except Exception as exc:
        key = cm.get_gemini_key() or ""
        detail = str(exc).replace(key,"<redacted>") if key else str(exc)
        print(f"{type(exc).__name__}: {detail[:700]}",flush=True)
        raise SystemExit(1)
