import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from core.speech_text import SpeechSegmenter, Pronunciations
from core.speech_audio import trim_boundary_silence
from core.speech_trace import SpeechTrace, TracedPCM


class SegmentationTests(unittest.TestCase):
    def test_world_cup_survives_transcript_gaps_without_becoming_three_recordings(self):
        s = SpeechSegmenter()
        out = []
        for chunk in ("Tickets for the World", " Cup final are expected to be", " quite costly."):
            out.extend(s.feed(chunk)); out.extend(s.ready(idle=True))
        self.assertEqual(out, ["Tickets for the World Cup final are expected to be quite costly."])

    def test_arbitrary_transport_slices_preserve_all_words_and_order(self):
        text = "World Cup. The system is operating normally. I will take care of that immediately."
        for size in (1, 2, 7, 23, 72, 999):
            s, out = SpeechSegmenter(), []
            for i in range(0, len(text), size):
                out.extend(s.feed(text[i:i+size]))
            out.extend(s.flush())
            self.assertEqual(" ".join(out).split(), text.split())

    def test_idle_is_not_permission_to_split_a_noun_phrase_or_auxiliary(self):
        for text in ("Tickets for the World", "Cup final are expected to be", "Artificial intelligence is changing the way we"):
            s = SpeechSegmenter(first_chars=10, phrase_chars=10)
            self.assertEqual(s.feed(text)+s.ready(idle=True), [])
            self.assertEqual(s.flush(), [text])

    def test_complete_clause_dispatches_before_rest_of_response(self):
        s = SpeechSegmenter(first_chars=30)
        self.assertEqual(s.feed("The system is operating normally, but more work is pending"), ["The system is operating normally,"])
        self.assertEqual(s.flush(), ["but more work is pending"])

    def test_abbreviations_dates_prices_decimals_and_quotes(self):
        text = 'Dr. Smith reviewed the U.S. report on Nov. 15, 2026 at 3:30 p.m. It costs $3.50. "All systems are normal..."'
        s, out = SpeechSegmenter(), []
        for char in text:
            out.extend(s.feed(char))
        out.extend(s.flush())
        self.assertEqual(out, ["Dr. Smith reviewed the U.S. report on Nov. 15, 2026 at 3:30 p.m. It costs $3.50.", '"All systems are normal..."'])

    def test_repeated_sentences_are_intentional_not_deduplicated(self):
        s = SpeechSegmenter()
        self.assertEqual(s.feed("No. No. ")+s.flush(), ["No.", "No."])


class PronunciationTests(unittest.TestCase):
    def test_default_dictionary_leaves_wording_numbers_and_dates_unchanged(self):
        p = Pronunciations()
        text = "World Cup tickets cost $350 on Nov. 15, 2026."
        self.assertEqual(p.apply(text), text)

    def test_only_targeted_whole_words_or_phrases_are_overridden(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"pronunciation.json"
            path.write_text(json.dumps({"overrides": {"World Cup": "w\u02c8\u025c\u0279ld k\u02c8\u028cp"}}))
            p = Pronunciations(path)
            self.assertEqual(p.apply("World Cup, world cup and World Cupboard."), "[World Cup](/w\u02c8\u025c\u0279ld k\u02c8\u028cp/), [world cup](/w\u02c8\u025c\u0279ld k\u02c8\u028cp/) and World Cupboard.")


class BoundaryAndTraceTests(unittest.TestCase):
    def test_only_speed_and_speech_transport_settings_change_the_historical_preset(self):
        from core.ultron_voice import load_config
        before = json.loads((Path(__file__).resolve().parents[1]/"voice_tests/conversation/before/ultron_voice.json").read_text())
        after = load_config()
        for key in before:
            if key not in ("speed", "latency", "speech"):
                self.assertEqual(after[key], before[key], key)
        self.assertEqual(after["speed"], 0.90)
    def test_only_edge_silence_is_trimmed_without_changing_internal_audio(self):
        voice = np.full(2400, .2, np.float32)
        x = np.concatenate([np.zeros(12000), voice, np.zeros(2400), voice, np.zeros(12000)]).astype(np.float32)
        y, info = trim_boundary_silence(x)
        self.assertEqual(info["trimmed_leading_samples"], 11520)
        self.assertEqual(info["trimmed_trailing_samples"], 9840)
        np.testing.assert_array_equal(y[480:7680], x[12000:19200])

    def test_trace_metadata_survives_the_real_receive_queue_slice_operation(self):
        trace = SpeechTrace(enabled=False)
        pcm = TracedPCM(b"123456", trace, 2)
        self.assertEqual(pcm[1:3], b"23")
        self.assertIs(pcm[1:3].trace, trace)
        self.assertEqual(pcm[1:3].segment, 2)

    def test_response_start_is_recorded_once_if_text_precedes_native_audio(self):
        trace = SpeechTrace()
        trace.mark_once("gemini_response_start", observed_from="output_transcription")
        trace.mark_once("gemini_response_start", observed_from="native_audio")
        self.assertEqual(len(trace.events), 1)
        self.assertEqual(trace.events[0]["observed_from"], "output_transcription")
