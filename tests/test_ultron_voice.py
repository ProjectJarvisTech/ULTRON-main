"""Run: python -m unittest discover -s tests -p test_ultron_voice.py -v"""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

from core.ultron_voice import DEFAULTS, UltronVoice, load_config
from providers import audio
from providers.tts_kokoro import KokoroTTS


def render(samples, size=1200, config=None):
    dsp = UltronVoice(config=config)
    pieces = [dsp.process(samples[i:i+size]) for i in range(0, len(samples), size)]
    pieces.append(dsp.flush())
    return np.concatenate(pieces)


def recovered(samples):
    return UltronVoice().process_segment(samples)


def recovered_provider_audio(samples):
    # The fixture yields two native Kokoro segments, so the historical chain
    # resets at the same boundaries as the recovered voice.py implementation.
    return np.concatenate([recovered(samples[:3301]), recovered(samples[3301:])])


class VoiceTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(7200)/24000
        self.signal = (0.3*np.sin(2*np.pi*180*t) + 0.08*np.sin(2*np.pi*2000*t)).astype(np.float32)

    def test_config_defaults_match_shipped_file(self):
        self.assertEqual(load_config(), DEFAULTS)

    def test_bypass_is_exact_and_has_no_tail(self):
        dsp = UltronVoice(config={"enabled": False})
        np.testing.assert_array_equal(dsp.process(self.signal), self.signal)
        self.assertEqual(len(dsp.flush()), 0)

    def test_irregular_chunk_sizes_are_equivalent(self):
        expected = render(self.signal, len(self.signal))
        for size in (1, 97, 256, 1200, 4093):
            np.testing.assert_allclose(render(self.signal, size), expected, atol=2e-7)

    def test_random_boundaries_and_short_utterances(self):
        for n in (0, 1, 17, 255, 256, 1792, 2048, 2049):
            samples = self.signal[:n]
            a = render(samples, 103)
            b = render(samples, 1200)
            np.testing.assert_allclose(a, b, atol=2e-7)
            self.assertTrue(np.isfinite(a).all())
        rng = np.random.default_rng(3)
        dsp = UltronVoice()
        pieces, i = [], 0
        while i < len(self.signal):
            size = int(rng.integers(1, 1900))
            pieces.append(dsp.process(self.signal[i:i+size])); i += size
        pieces.append(dsp.flush())
        np.testing.assert_allclose(np.concatenate(pieces), render(self.signal), atol=2e-7)

    def test_pitch_changes_frequency_without_changing_duration(self):
        cfg = deepcopy(DEFAULTS)
        for key in ("eq", "compression", "metallic", "growl", "echo", "reverb", "limiter"):
            cfg[key]["enabled"] = False
        t = np.arange(48000)/24000
        signal = (0.2*np.sin(2*np.pi*240*t)).astype(np.float32)
        for semitones in (0, -2, -5, -12):
            cfg["pitch"]["semitones"] = semitones
            out = render(signal, 997, cfg)
            self.assertEqual(len(out), len(signal))
            mid = out[6000:42000]
            freq = np.argmax(np.abs(np.fft.rfft(mid*np.hanning(len(mid)))))*24000/len(mid)
            self.assertAlmostEqual(freq, 240*2**(semitones/12), delta=1)

    def test_reset_discards_all_history(self):
        dsp = UltronVoice()
        dsp.process(self.signal)
        dsp.reset()
        np.testing.assert_array_equal(dsp.process(np.zeros(6000)), np.zeros(4096, np.float32))
        np.testing.assert_array_equal(dsp.flush(), np.zeros(1904, np.float32))
        self.assertEqual(len(dsp.flush()), 0)

    def test_consecutive_utterances_equal_fresh_instances(self):
        dsp = UltronVoice()
        for signal in (self.signal, self.signal[::-1]):
            result = np.concatenate([dsp.process(signal), dsp.flush()])
            np.testing.assert_array_equal(result, render(signal))

    def test_output_ceiling_and_bad_samples(self):
        signal = np.random.default_rng(7).normal(0, 3, 18000).astype(np.float32)
        signal[:3] = [np.nan, np.inf, -np.inf]
        out = render(signal, 331)
        self.assertTrue(np.isfinite(out).all())
        self.assertLessEqual(float(np.max(np.abs(out))), 0.98+1e-7)
        pcm = np.frombuffer(audio.to_pcm16(out), dtype="<i2")
        self.assertLess(np.max(np.abs(pcm)), 32767)

    def test_invalid_configuration_bypasses_safely(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"invalid.json"
            for text in ('{', '{"echo":{"feedback":1}}', '{"reverb":{"wet":5}}', '{"enabled":"false"}'):
                path.write_text(text)
                with self.assertLogs("core.ultron_voice", level="WARNING"):
                    self.assertFalse(load_config(path)["enabled"])

    def test_ranges_are_enforced(self):
        dsp = UltronVoice(config={"speed": 5, "pitch": {"semitones": -8}})
        self.assertEqual(dsp.config["speed"], 1.2)
        self.assertEqual(dsp.config["pitch"]["semitones"], -8)

    def test_other_sample_rates(self):
        for sr in (16000, 44100, 48000):
            dsp = UltronVoice(sample_rate=sr)
            result = np.concatenate([dsp.process(self.signal), dsp.flush()])
            self.assertTrue(np.isfinite(result).all())


class ProviderTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = KokoroTTS()
        t = np.arange(7200)/24000
        self.signal = (0.2*np.sin(2*np.pi*220*t)).astype(np.float32)
        self.calls = []

        def pipeline(text, **kwargs):
            self.calls.append(kwargs)
            # Representative Kokoro sentence chunks, without model latency.
            yield text, "", self.signal[:3301]
            yield text, "", self.signal[3301:]
        self.provider._pipeline = pipeline

    async def collect(self):
        return b"".join([p async for p in self.provider.speak("Systems online. Standing by.")])

    async def test_actual_provider_pcm_is_processed_before_playback(self):
        pcm = await self.collect()
        self.assertEqual(pcm, audio.to_pcm16(recovered_provider_audio(self.signal)))
        self.assertEqual(self.calls[0], {"voice": "am_michael", "speed": 0.90})
        self.assertEqual(pcm, await self.collect())

    async def test_model_warmup_and_speech_share_one_persistent_worker(self):
        pipeline = self.provider._pipeline
        threads, texts = [], []
        def observe(text, **kwargs):
            threads.append(threading.get_ident())
            texts.append(text)
            yield from pipeline(text, **kwargs)
        self.provider._pipeline = observe
        await self.provider.warmup()
        await self.provider.warmup()
        await self.collect()
        await self.collect()
        self.assertEqual(len(set(threads)), 1)
        self.assertEqual(texts.count("Ready."), 1)

    async def test_repeat_cache_preserves_audio_and_invalidates_when_speed_changes(self):
        first = await self.collect()
        count = len(self.calls)
        self.assertEqual(await self.collect(), first)
        self.assertEqual(len(self.calls), count)
        self.provider.speed = 0.95
        await self.collect()
        self.assertGreater(len(self.calls), count)

    async def test_synthesis_and_dsp_have_separate_timestamps(self):
        from core.speech_trace import SpeechTrace
        trace = SpeechTrace()
        b"".join([p async for p in self.provider.speak("Test timing.", trace=trace)])
        stages = [event["stage"] for event in trace.events]
        self.assertLess(stages.index("kokoro_synthesis_start"), stages.index("kokoro_synthesis_end"))
        self.assertLess(stages.index("kokoro_synthesis_end"), stages.index("dsp_start"))
        self.assertLess(stages.index("dsp_start"), stages.index("dsp_end"))

    async def test_disabled_provider_dsp_returns_original_pcm(self):
        self.provider.settings["enabled"] = False
        self.assertEqual(await self.collect(), audio.to_pcm16(self.signal))

    async def test_interrupt_and_new_utterance_have_no_old_tails(self):
        stream = self.provider.speak("Interrupt me.")
        self.assertTrue(await anext(stream))
        self.provider.interrupt()
        with self.assertRaises(StopAsyncIteration):
            await anext(stream)
        self.assertEqual(await self.collect(), audio.to_pcm16(recovered_provider_audio(self.signal)))

    async def test_task_cancellation_does_not_strand_full_queue(self):
        stream = self.provider.speak("Cancel me.")
        await anext(stream)
        # Let the producer fill its bounded queue before cancellation.
        await asyncio.sleep(0.08)
        await stream.aclose()
        self.assertEqual(await self.collect(), audio.to_pcm16(recovered_provider_audio(self.signal)))

    async def test_dsp_initialization_failure_falls_back_to_dry_kokoro(self):
        with patch("core.ultron_voice.UltronVoice", side_effect=RuntimeError("test")):
            with self.assertLogs("providers.tts_kokoro", level="ERROR"):
                self.assertEqual(await self.collect(), audio.to_pcm16(self.signal))

    async def test_inference_error_is_reported(self):
        def broken(*args, **kwargs):
            raise RuntimeError("inference failed")
        self.provider._pipeline = broken
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            await self.collect()

    async def test_cancellation_during_inference_discards_late_model_output(self):
        entered, release = threading.Event(), threading.Event()
        calls = []
        def pipeline(text, **kwargs):
            calls.append(text)
            if len(calls) == 1:
                entered.set()
                release.wait(2)
                yield text, "", np.ones(12000, np.float32)
            else:
                yield text, "", self.signal
        self.provider._pipeline = pipeline
        old_stream = self.provider.speak("Old response.")
        pending = asyncio.create_task(anext(old_stream))
        self.assertTrue(await asyncio.to_thread(entered.wait, 1))
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        new_response = asyncio.create_task(self.collect())
        release.set()
        self.assertEqual(await asyncio.wait_for(new_response, 2), audio.to_pcm16(recovered(self.signal)))

    async def test_runtime_dsp_failure_bypasses_without_losing_current_block(self):
        self.provider.settings["enabled"] = False
        with patch("core.ultron_voice.UltronVoice.process_segment", side_effect=RuntimeError("bad effect")):
            with self.assertLogs("providers.tts_kokoro", level="ERROR"):
                self.assertEqual(await self.collect(), audio.to_pcm16(self.signal))

    def test_discovery_and_gemini_path_isolation(self):
        from providers import registry
        self.assertIsNotNone(registry.get_declaration("kokoro"))
        # main.py retains its original Gemini data path and device/viseme path.
        source = (Path(__file__).resolve().parents[1]/"main.py").read_text(encoding="utf-8")
        self.assertNotIn("from core.ultron_voice import", source)
        self.assertNotIn("tts_kokoro", source)


class LegacyTests(unittest.TestCase):
    def test_legacy_kokoro_uses_the_same_dsp_and_forwards_stop(self):
        from core.tts import KokoroTTSEngine, TTSPlayer
        engine = KokoroTTSEngine.__new__(KokoroTTSEngine)
        engine._voice_settings = load_config()
        engine.voice, engine.speed = "am_michael", 0.75
        engine._lock = threading.Lock()
        engine._stop = threading.Event()
        signal = np.random.default_rng(1).normal(0, 0.1, 6000).astype(np.float32)
        engine._pipeline = lambda *args, **kwargs: iter([("", "", signal)])
        played = []
        with patch("core.tts._play_np", side_effect=lambda samples, sr: played.append(samples)):
            engine.speak("Test.")
        np.testing.assert_array_equal(np.concatenate(played), recovered(signal))
        with patch("core.tts.sd.stop") as stop:
            TTSPlayer(engine).stop()
            stop.assert_called_once()
        self.assertTrue(engine._stop.is_set())


if __name__ == "__main__":
    unittest.main()
