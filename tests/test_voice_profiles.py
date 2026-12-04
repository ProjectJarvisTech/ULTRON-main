"""Real offline Christopher audio, profile DSP, streaming and pitch checks."""
import asyncio
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from core.speech_trace import TracedPCM
from core.voice_profile_audio import ProfileAudio
from core.voice_profiles import CHRISTOPHER_PROFILES
from providers import audio
from providers.tts_ultron_reference import UltronReferenceTTS, _decode_and_warp

ROOT = Path(__file__).resolve().parents[1]
METALLIC = CHRISTOPHER_PROFILES["deep_vocal_metallic"]


class ProfileDSPTests(unittest.TestCase):
    def render(self, pcm, chunk_samples=960, profile=METALLIC):
        processor = ProfileAudio(profile, audio.SPEAKER_RATE)
        packets = []
        for start in range(0, len(pcm), chunk_samples * 2):
            part = pcm[start:start + chunk_samples * 2]
            packets.extend(processor.process(TracedPCM(part, articulation=part)))
            self.assertLess(processor.pending.shape[1], processor.frame)
        packets.extend(processor.flush())
        self.assertEqual(processor.flush(), [])
        self.assertTrue(all(len(p) == len(p.articulation) for p in packets))
        return b"".join(packets), b"".join(p.articulation for p in packets)

    def test_065_speed_and_independent_formant_locked_pitch(self):
        rate = audio.SPEAKER_RATE
        tone = (0.5 * np.sin(2 * np.pi * 180 * np.arange(rate * 2) / rate) * 32767).astype("<i2").tobytes()
        from pedalboard import time_stretch
        with patch("pedalboard.time_stretch", wraps=time_stretch) as stretch:
            wet, dry = self.render(tone)
        self.assertTrue(stretch.call_args_list)
        self.assertTrue(all(call.kwargs["preserve_formants"] for call in stretch.call_args_list))
        self.assertEqual(len(wet) // 2, round(len(tone) / 2 / .65))
        samples = np.frombuffer(wet, dtype="<i2").astype(float) / 32768
        reference = np.frombuffer(dry, dtype="<i2").astype(float) / 32768
        # Speed is independent of the requested main-voice pitch change.
        spectrum = np.abs(np.fft.rfft(samples[rate:rate * 3] * np.hanning(rate * 2)))
        fundamental = np.fft.rfftfreq(rate * 2, 1 / rate)[np.argmax(spectrum)]
        self.assertAlmostEqual(fundamental, 180 * 2 ** (-6 / 12), delta=2)
        np.testing.assert_array_equal(samples, reference)
        self.assertTrue(np.isfinite(samples).all())
        self.assertLessEqual(np.max(np.abs(samples)), 10 ** (-1 / 20))

    def test_growl_is_a_parallel_octave_from_source_instead_of_main_pitch(self):
        rate = audio.SPEAKER_RATE
        source = (0.18 * np.sin(2 * np.pi * 180 * np.arange(rate * 2) / rate) * 32767).astype("<i2").tobytes()
        wet, _ = self.render(source)
        without, _ = self.render(source, profile=replace(METALLIC, dsp=replace(METALLIC.dsp, growl_mix=0)))
        def magnitude(pcm, hz):
            samples = np.frombuffer(pcm, dtype="<i2")[rate:rate * 3].astype(float)
            spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
            return max(spectrum[round(hz * 2) - 2:round(hz * 2) + 3])
        self.assertGreater(magnitude(wet, 90), 5 * magnitude(without, 90))
        self.assertGreater(magnitude(wet, 180 * 2 ** (-6 / 12)), magnitude(wet, 90))

    def test_full_scale_input_is_soft_limited_with_headroom(self):
        rng = np.random.default_rng(9)
        signal = rng.integers(-32768, 32767, 36_000, dtype=np.int16).tobytes()
        wet, _ = self.render(signal)
        samples = np.frombuffer(wet, dtype="<i2").astype(float) / 32768
        self.assertTrue(np.isfinite(samples).all())
        self.assertLessEqual(np.max(np.abs(samples)), 10 ** (-1 / 20))

    def test_legacy_wet_audio_is_not_processed_twice(self):
        processor = ProfileAudio(METALLIC, audio.SPEAKER_RATE)
        packets = processor.process(TracedPCM(b"\x00\x60" * 24_000, articulation=bytes(48_000)))
        packets.extend(processor.flush())
        self.assertEqual(b"".join(packets), bytes(2 * round(24_000 / .65)))

    def test_requested_effect_settings_are_isolated_from_original_profile(self):
        self.assertIsNone(CHRISTOPHER_PROFILES["deep_vocal"].dsp)
        self.assertEqual(CHRISTOPHER_PROFILES["deep_vocal"].playback_speed, 1)
        c = METALLIC.dsp
        self.assertEqual(METALLIC.playback_speed, .65)
        self.assertGreaterEqual(c.growl_mix, .22)
        self.assertLessEqual(c.growl_mix, .25)
        self.assertLess(c.pitch_semitones, -5)
        self.assertLessEqual(c.reverb_wet, .1)
        self.assertTrue(c.preserve_formants)

    def test_chunk_boundaries_do_not_change_audio_or_drop_final_samples(self):
        rng = np.random.default_rng(2)
        signal = rng.integers(-3000, 3000, 31_417, dtype=np.int16).tobytes()
        whole = self.render(signal, chunk_samples=100_000)
        streamed = self.render(signal, chunk_samples=719)
        self.assertEqual(whole, streamed)
        self.assertEqual(len(whole[0]) // 2, round(len(signal) / 2 / .65))

    def test_short_silent_and_empty_utterances_remain_quiet(self):
        for size in (0, 1, 960, 24_000):
            with self.subTest(size=size):
                wet, dry = self.render(b"\0\0" * size)
                self.assertEqual(wet, b"\0\0" * round(size / .65))
                self.assertEqual(dry, wet)


class ChristopherAudioTests(unittest.IsolatedAsyncioTestCase):
    async def test_cached_greeting_original_is_exact_and_ultron_is_065_duration(self):
        encoded = (ROOT / "providers/voice_assets/morning.mp3").read_bytes()
        expected, expected_dry = _decode_and_warp(encoded)
        with patch("edge_tts.Communicate", side_effect=AssertionError("Use existing local clip")):
            original = [p async for p in UltronReferenceTTS().speak("Good morning, sir.")]
            variant = [p async for p in UltronReferenceTTS({"profile": "deep_vocal_metallic"}).speak("Good morning, sir.")]
        self.assertEqual(b"".join(original), expected)
        self.assertEqual(b"".join(p.articulation for p in original), expected_dry)
        self.assertEqual(sum(map(len, variant)) // 2, round(len(expected) / 2 / .65))
        self.assertTrue(all(len(p) == len(p.articulation) <= 1920 for p in variant))
        self.assertTrue(any(variant))

    async def test_metallic_stream_keeps_christopher_settings_and_starts_before_synthesis_ends(self):
        encoded = (ROOT / "providers/voice_assets/morning-news.mp3").read_bytes()
        release = asyncio.Event()

        async def stream():
            yield {"type": "audio", "data": encoded[:10_080]}
            await release.wait()
            yield {"type": "audio", "data": encoded[10_080:]}

        provider = UltronReferenceTTS({"profile": "deep_vocal_metallic"})
        with patch("edge_tts.Communicate", return_value=SimpleNamespace(stream=stream)) as request:
            async with aclosing(provider.speak("This is still Christopher.")) as speech:
                first = await asyncio.wait_for(anext(speech), 4)
                self.assertTrue(first)
                self.assertFalse(release.is_set())
                release.set()
                packets = [first] + [p async for p in speech]
        request.assert_called_once_with("This is still Christopher.", "en-US-ChristopherNeural",
                                        rate="+15%", pitch="-18Hz")
        expected, _ = _decode_and_warp(encoded)
        self.assertEqual(sum(map(len, packets)) // 2, round(len(expected) / 2 / .65))

    async def test_cancelled_utterance_does_not_leak_effect_state_into_next_reply(self):
        provider = UltronReferenceTTS({"profile": "deep_vocal_metallic"})
        async with aclosing(provider.speak("Good morning, sir.")) as speech:
            first = await anext(speech)
        next_reply = [p async for p in provider.speak("Good morning, sir.")]
        self.assertEqual(next_reply[0], first)


if __name__ == "__main__":
    unittest.main()
