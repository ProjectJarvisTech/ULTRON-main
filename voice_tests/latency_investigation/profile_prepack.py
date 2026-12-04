"""Test frozen FP32 convolution prepacking; reject any quality/length change."""
import asyncio
import json
import os
from pathlib import Path
import time
import wave

import numpy as np

from providers.tts_kokoro import KokoroTTS


async def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tts = KokoroTTS()
    await tts.warmup()
    def run():
        import torch
        from .prepack_experiment import prepack_convolutions
        from core.tts import _to_numpy
        from core.ultron_voice import UltronVoice
        from providers import audio
        def measure():
            torch.manual_seed(2718)
            start = time.perf_counter()
            x = np.concatenate([_to_numpy(r[2]).copy() for r in tts._generate("The system is operating normally.")])
            return x, time.perf_counter()-start
        original, before = measure()
        model = tts._pipeline.model
        start = time.perf_counter()
        changed, restore = prepack_convolutions(model)
        setup = time.perf_counter()-start
        packed, first = measure()
        packed2, second = measure()
        result = {"text":"The system is operating normally.","before_seconds":before,
                  "prepack_setup_seconds":setup,"after_first_seconds":first,"after_warm_seconds":second,
                  "converted_convolutions":changed,
                  "same_sample_count":len(original)==len(packed),
                  "max_raw_difference":float(np.max(np.abs(original-packed))),
                  "rmse_raw":float(np.sqrt(np.mean((original-packed)**2))),
                  "close_at_1e_5":bool(np.allclose(original,packed,rtol=1e-5,atol=1e-5))}
        baseline_dsp = UltronVoice(config={"latency":{"parallel_dsp":False}}).process_segment(original)
        packed_dsp = UltronVoice(config={"latency":{"parallel_dsp":True}}).process_segment(packed)
        result["dsp_max_difference"] = float(np.max(np.abs(baseline_dsp-packed_dsp)))
        result["dsp_rmse"] = float(np.sqrt(np.mean((baseline_dsp-packed_dsp)**2)))
        for name, samples in (("quality_before",baseline_dsp),("quality_after",packed_dsp)):
            with wave.open(str(Path(__file__).parent/(name+".wav")),"wb") as wav:
                wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(24000)
                wav.writeframes(audio.to_pcm16(samples))
        # Alternating order prevents CPU temperature/frequency drift from being
        # mistaken for a packing gain. Every sample runs actual model inference.
        comparisons = []
        is_packed = True
        for order in (("packed","native"),("native","packed"),("packed","native")):
            row = {}
            for mode in order:
                if mode == "native" and is_packed:
                    restore()
                    is_packed = False
                elif mode == "packed" and not is_packed:
                    _, restore = prepack_convolutions(model)
                    is_packed = True
                _, row[mode] = measure()
            comparisons.append(row)
        result["alternating_seconds"] = comparisons
        return result
    result = await asyncio.get_running_loop().run_in_executor(tts._executor, run)
    (Path(__file__).parent/"prepack_validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    asyncio.run(main())
