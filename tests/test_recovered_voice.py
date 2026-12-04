"""Independent historical-source oracle and low-latency dispatch regressions."""
import asyncio
import importlib.util
from pathlib import Path
import unittest

import numpy as np

from core.ultron_voice import UltronVoice, load_config
import test_gemini_ultron as bridge_fixtures
from test_gemini_ultron import collect_turn
from providers.base import Msg


class RecoveredVoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1]/"voice_tests/recovered/ultron_voice_original.py"
        spec = importlib.util.spec_from_file_location("historical_oracle", path)
        cls.original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.original)

    def test_exact_original_operators_match_independent_source(self):
        rng = np.random.default_rng(7)
        voice = UltronVoice()
        for n in (1, 1200, 6000, 24000):
            x = rng.normal(0, 0.16, n).astype(np.float32)
            np.testing.assert_array_equal(voice.process_segment(x), self.original.apply_ultron_processing(x))

    def test_historical_dsp_is_preserved_with_the_selected_conversation_speed(self):
        cfg = load_config()
        self.assertEqual((cfg["kokoro_voice"], cfg["speed"], cfg["pitch"]["semitones"]), ("am_michael", 0.90, -5))
        self.assertEqual(cfg["compression"]["ratio"], 4)
        self.assertEqual(cfg["reverb"]["wet"], 0.10)
        self.assertEqual(cfg["growl"]["mix"], 0.18)
        self.assertEqual(cfg["metallic"]["saturation_mix"], 0.11)

    def test_optional_growl_and_formants_are_configurable_without_clipping(self):
        x = (0.2*np.sin(np.arange(18000)*2*np.pi*180/24000)).astype(np.float32)
        cfg = load_config()
        baseline = UltronVoice(config=cfg).process_segment(x)
        cfg["growl"]["enabled"] = False
        without_growl = UltronVoice(config=cfg).process_segment(x)
        self.assertFalse(np.array_equal(baseline, without_growl))
        cfg["pitch"]["preserve_formants"] = True
        preserved = UltronVoice(config=cfg).process_segment(x)
        self.assertEqual(len(preserved), len(x))
        self.assertTrue(np.isfinite(preserved).all())
        self.assertLessEqual(float(np.max(np.abs(preserved))), 0.980001)

    def test_transport_sizes_cannot_change_the_rendered_segment(self):
        from providers import audio
        x = np.random.default_rng(2).normal(0, 0.1, 12000).astype(np.float32)
        pcm = audio.to_pcm16(UltronVoice().process_segment(x))
        for ms in (10, 20, 50, 100):
            self.assertEqual(b"".join(audio.chunk(pcm, ms=ms)), pcm)

    def test_parallel_branches_match_sequential_chain_on_recorded_speech(self):
        import wave
        path = Path(__file__).resolve().parents[1]/"voice_tests/latency_investigation/before.wav"
        with wave.open(str(path), "rb") as recording:
            self.assertEqual((recording.getframerate(), recording.getnchannels()), (24000, 1))
            x = np.frombuffer(recording.readframes(24000*3), dtype="<i2").astype(np.float32)/32768
        serial = UltronVoice(config={"latency":{"parallel_dsp":False}}).process_segment(x)
        parallel = UltronVoice(config={"latency":{"parallel_dsp":True}}).process_segment(x)
        np.testing.assert_array_equal(parallel, serial)
        np.testing.assert_array_equal(parallel, self.original.apply_ultron_processing(x))


class LatencyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        await bridge_fixtures.BridgeTests.asyncSetUp(self)
    # Use the same controlled Live/TTS fixture; test dispatch BEFORE turn_end.
    async def test_sentence_final_punctuation_dispatches_without_next_chunk(self):
        self.live.put(Msg.said("Systems online."))
        pending = asyncio.create_task(collect_turn(self.bridge))
        await asyncio.wait_for(self.tts.started.wait(), 0.2)
        self.assertEqual(self.tts.said, ["Systems online."])
        self.assertFalse(pending.done())
        self.live.put(Msg.turn_end())
        await asyncio.wait_for(pending, 1)

    async def test_complete_punctuated_clause_dispatches_on_idle_before_turn_end(self):
        self.bridge.latency["flush_ms"] = 25
        self.live.put(Msg.said("I am monitoring your systems,"))
        pending = asyncio.create_task(collect_turn(self.bridge))
        await asyncio.wait_for(self.tts.started.wait(), 0.2)
        self.assertEqual(self.tts.said, ["I am monitoring your systems,"])
        self.assertFalse(pending.done())
        self.live.put(Msg.turn_end())
        await asyncio.wait_for(pending, 1)

    async def test_interrupt_cancels_partial_text_timer(self):
        self.bridge.latency["flush_ms"] = 25
        self.live.put(Msg.said("This pending phrase must disappear"))
        pending = asyncio.create_task(collect_turn(self.bridge))
        await asyncio.sleep(0.005)
        self.bridge.interrupt()
        await asyncio.wait_for(pending, 1)
        await asyncio.sleep(0.04)
        self.assertEqual(self.tts.said, [])
