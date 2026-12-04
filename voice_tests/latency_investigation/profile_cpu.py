"""Profile real uncached Kokoro FP32 inference without changing the voice."""
import asyncio
import json
import os
from pathlib import Path
import time

import numpy as np

from providers.tts_kokoro import KokoroTTS

ROOT = Path(__file__).resolve().parent
TEXT = "The system is operating normally."


async def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tts = KokoroTTS()
    await tts.warmup()
    def profile():
        import torch
        from core.tts import _to_numpy
        outputs, rows = [], []
        for mkldnn, denormal in ((True, False), (True, True), (False, False), (False, True)):
            torch.set_flush_denormal(denormal)
            with torch.backends.mkldnn.flags(enabled=mkldnn):
                torch.manual_seed(2718)
                start = time.perf_counter()
                x = np.concatenate([_to_numpy(result[2]).copy() for result in tts._generate(TEXT)])
                elapsed = time.perf_counter()-start
            outputs.append(x)
            n = min(len(x), len(outputs[0]))
            row = {"mkldnn": mkldnn, "flush_denormal": denormal,
                   "seconds": elapsed, "samples": len(x),
                   "max_difference_vs_first": float(np.max(np.abs(x[:n]-outputs[0][:n]))),
                   "rmse_vs_first": float(np.sqrt(np.mean((x[:n]-outputs[0][:n])**2)))}
            rows.append(row)
            print(json.dumps(row), flush=True)
        torch.set_flush_denormal(False)
        torch.manual_seed(2718)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
            list(tts._generate(TEXT))
        operators = [{"name": e.key, "self_cpu_ms": e.self_cpu_time_total/1000, "calls": e.count}
                     for e in sorted(p.key_averages(), key=lambda e:e.self_cpu_time_total, reverse=True)[:20]]
        return {"text":TEXT,"voice":tts.voice,"speed":tts.speed,"real_uncached_inference":True,
                "thread_count":torch.get_num_threads(),"variants":rows,"operators":operators}
    result = await asyncio.get_running_loop().run_in_executor(tts._executor, profile)
    (ROOT/"cpu_profile.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"operators":result["operators"]}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
