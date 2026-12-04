"""Clock arithmetic, source attribution and conservative clause dispatch."""
import unittest

from core.speech_text import SpeechSegmenter
from core.speech_trace import SpeechTrace


class StageTimingTests(unittest.TestCase):
    def test_intervals_telescope_and_negative_turn_end_is_early_audio(self):
        trace = SpeechTrace()
        stages = [
            ("first_transcript_received", 0), ("phrase_last_transcript", 100),
            ("phrase_ready", 120), ("tts_job_start", 125),
            ("voice_ready_for_phrase", 128),
            ("tts_worker_submit", 130), ("tts_worker_start", 140),
            ("model_lock_wait_start", 145), ("model_lock_acquired", 150),
            ("kokoro_synthesis_start", 160), ("kokoro_synthesis_end", 1000),
            ("dsp_start", 1002), ("dsp_end", 1100), ("pcm_enqueue", 1110),
            ("pcm_delivered", 1112), ("playback_queue_submit", 1115),
            ("speaker_write_start", 1120), ("gemini_turn_end", 2000),
        ]
        for stage, ms in stages:
            trace.mark(stage, at=trace.origin+ms/1000, segment=0)
        # Later native-generator completion and another phrase cannot replace
        # the first actual inference/phrase timings.
        trace.mark("kokoro_synthesis_end", at=trace.origin+3, segment=0, has_audio=False)
        trace.mark("phrase_last_transcript", at=trace.origin+4, segment=1)
        summary = trace.first_phrase_summary()
        times = summary["durations_ms"]
        independent = [v for k, v in times.items()
                       if not k.startswith("first_text_") and k != "pcm_minus_live_turn_end_ms"]
        self.assertAlmostEqual(sum(independent), 1120)
        self.assertAlmostEqual(times["tts_warmup_wait_ms"], 3)
        self.assertAlmostEqual(times["provider_setup_ms"], 2)
        self.assertAlmostEqual(times["kokoro_inference_ms"], 840)
        self.assertAlmostEqual(times["phrase_accumulation_ms"], 100)
        self.assertAlmostEqual(times["first_text_to_pcm_ms"], 1112)
        self.assertAlmostEqual(times["pcm_minus_live_turn_end_ms"], -888)
        self.assertFalse(summary["cached_audio"])

    def test_missing_or_cached_inference_is_unknown_not_zero(self):
        trace = SpeechTrace()
        trace.mark("synthesis_cache_hit", segment=0)
        summary = trace.first_phrase_summary()
        self.assertTrue(summary["cached_audio"])
        self.assertIsNone(summary["durations_ms"]["kokoro_inference_ms"])

    def test_actual_writer_call_supersedes_dispatch_estimate(self):
        trace = SpeechTrace()
        trace.mark("speaker_write_start", at=trace.origin+.1, segment=0)
        trace.mark("speaker_write_call", at=trace.origin+.2, segment=0)
        summary = trace.first_phrase_summary()
        self.assertAlmostEqual(summary["points_ms"]["playback_write"], 200)
        self.assertEqual(summary["playback_timestamp_source"], "actual_stream_write_call")

    def test_backdated_source_event_and_once_per_segment(self):
        trace = SpeechTrace()
        trace.mark("phrase_last_transcript", at=trace.origin+.25, segment=0, update=2)
        for segment in (0, 0, 1):
            trace.mark_once("pcm_enqueue", identity=segment, segment=segment)
        self.assertAlmostEqual(trace.events[0]["elapsed_ms"], 250)
        self.assertEqual([e["segment"] for e in trace.events[1:]], [0, 1])


class EarlyClauseTests(unittest.TestCase):
    def test_lookahead_event_is_not_mistaken_for_phrase_source(self):
        segmenter = SpeechSegmenter()
        self.assertEqual(segmenter.feed("The system is operating normally.", source=(1, 1)), [])
        self.assertEqual(segmenter.feed(" I will take care of that immediately.", source=(2, 2)),
                         ["The system is operating normally."])
        self.assertEqual(segmenter.ready_sources, [(1, 1)])
        self.assertEqual(segmenter.ready(idle=True), ["I will take care of that immediately."])
        self.assertEqual(segmenter.ready_sources, [(2, 2)])

    def test_multiple_boundaries_word_fragments_and_flush_keep_source(self):
        segmenter = SpeechSegmenter()
        segmenter.feed("The system is operating norm", source=(1, 1))
        self.assertEqual(segmenter.feed("ally. Ready. Next phrase", source=(2, 2)),
                         ["The system is operating normally.", "Ready."])
        self.assertEqual(segmenter.ready_sources, [(2, 2), (2, 2)])
        self.assertEqual(segmenter.flush(), ["Next phrase"])
        self.assertEqual(segmenter.ready_sources, [(2, 2)])

    def test_short_complete_clause_does_not_wait_for_character_threshold(self):
        segmenter = SpeechSegmenter(first_chars=72)
        self.assertEqual(segmenter.feed("The system is operating normally, and I will check the network"),
                         ["The system is operating normally,"])
        self.assertEqual(segmenter.flush(), ["and I will check the network"])

    def test_comma_inside_subject_cannot_force_early_speech(self):
        segmenter = SpeechSegmenter(first_chars=10)
        self.assertEqual(segmenter.feed("The big, metallic World Cup"), [])
        self.assertEqual(segmenter.ready(idle=True), [])


class LiveSourceAttributionTests(unittest.IsolatedAsyncioTestCase):
    async def test_bridge_records_contributing_event_not_later_lookahead(self):
        from test_gemini_ultron import LiveFixture, TTSFixture, collect_turn
        from providers.base import Msg
        from providers.engine_gemini_ultron import GeminiUltronSession
        live, tts = LiveFixture(), TTSFixture()
        bridge = GeminiUltronSession(live, tts, log=lambda message: None)
        self.addAsyncCleanup(bridge.close)
        live.put(Msg.said("The system is operating normally."),
                 Msg.said(" I will take care of that immediately."), Msg.turn_end())
        result = await collect_turn(bridge)
        trace = next(e.data.trace for e in result if e.data)
        origins = [e for e in trace.events if e["stage"] == "phrase_last_transcript"]
        self.assertEqual([(e["segment"], e["update"]) for e in origins], [(0, 1), (1, 2)])


if __name__ == "__main__":
    unittest.main()
