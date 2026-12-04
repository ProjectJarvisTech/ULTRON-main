"""Inspect native Kokoro word timings for the reported World Cup sentence."""
import asyncio
import json
import os
from pathlib import Path

from providers.tts_kokoro import KokoroTTS
from core.tts import _to_numpy
from core.ultron_voice import UltronVoice
from core.speech_audio import trim_boundary_silence


async def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    tts = KokoroTTS()
    await tts.warmup()
    def inspect():
        records = []
        for result in tts._generate("Tickets for the World Cup final are expected to be quite costly."):
            x = UltronVoice(config=tts.settings).process_segment(_to_numpy(result[2]))
            _, trim = trim_boundary_silence(x)
            tokens = [{"word": token.text, "phonemes": token.phonemes,
                       "start_seconds": token.start_ts, "end_seconds": token.end_ts}
                      for token in result.tokens]
            records.append({"phonemes": result[1], "tokens": tokens, "edge_trim": trim})
        return records
    records = await asyncio.get_running_loop().run_in_executor(tts._executor, inspect)
    path = Path(__file__).resolve().parent/"conversation/world_cup_tokens.json"
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(records, ensure_ascii=True))


if __name__ == "__main__":
    asyncio.run(main())
