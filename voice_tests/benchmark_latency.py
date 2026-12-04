"""Profile cached Kokoro on one persistent worker; no network or playback."""
import asyncio
import json
import os
from pathlib import Path
import time

from providers.tts_kokoro import KokoroTTS


async def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tts = KokoroTTS()
    print("Warming cached Michael on the persistent inference worker...", flush=True)
    await tts.warmup()
    def measure(threads):
        import torch
        from core.tts import _to_numpy
        from core.ultron_voice import UltronVoice
        torch.set_num_threads(threads)
        t0 = time.perf_counter()
        with torch.inference_mode():
            chunks = [_to_numpy(x) for _, _, x in tts._pipeline("Systems online.", voice=tts.voice, speed=tts.speed)]
        synth = time.perf_counter()-t0
        t0 = time.perf_counter()
        dsp = UltronVoice()
        for chunk in chunks:
            dsp.process_segment(chunk)
        return {"threads": threads, "synthesis_seconds": synth,
                "dsp_seconds": time.perf_counter()-t0,
                "audio_seconds": sum(map(len, chunks))/24000}
    results = []
    for threads in (1, 2, 4):
        result = await asyncio.get_running_loop().run_in_executor(tts._executor, measure, threads)
        results.append(result)
        print(json.dumps(result), flush=True)
    path = Path(__file__).resolve().parent/"recovered/cpu_latency_profile.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
