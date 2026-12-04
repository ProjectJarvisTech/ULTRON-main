"""Live transcript -> real Kokoro adapter/DSP -> real playback/viseme path.

The server, model inference and speaker hardware are replaced in unit tests.
The optional voice_tests.verify_live_ultron script also runs genuine Kokoro.
"""
import ast
import asyncio
from contextlib import aclosing, asynccontextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import time
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from providers import audio
from providers.base import Msg, ServerContent, ToolCall, FunctionCall, Transcription
from providers.engine_gemini_ultron import GeminiUltronSession
from providers.tts_kokoro import KokoroTTS
from core import outcome
from core.ultron_voice import UltronVoice
from test_provider_modes import TemporaryConfig, fixture, startup_class
from memory import config_manager as cm

ROOT = Path(__file__).resolve().parents[1]


class LiveFixture:
    def __init__(self):
        self.queue = asyncio.Queue()
        self.send_realtime_input = AsyncMock()
        self.send_client_content = AsyncMock()
        self.send_tool_response = AsyncMock()

    async def receive(self):
        while True:
            event = await self.queue.get()
            if isinstance(event, Exception):
                raise event
            yield event
            if event.server_content and event.server_content.turn_complete:
                return

    def put(self, *events):
        for event in events:
            self.queue.put_nowait(event)


class TTSFixture:
    def __init__(self):
        self.said = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.interrupt = Mock()
        self.warmup = AsyncMock()

    async def speak(self, text):
        self.said.append(text)
        self.started.set()
        await self.release.wait()
        yield b"kokoro-pcm"


async def collect_turn(bridge):
    return [event async for event in bridge.receive()]


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.live, self.tts = LiveFixture(), TTSFixture()
        self.log = Mock()
        self.bridge = GeminiUltronSession(self.live, self.tts, log=self.log)
        self.addAsyncCleanup(self.bridge.close)

    async def test_native_audio_is_discarded_and_transcript_is_spoken_once(self):
        handle = object()
        self.live.put(Msg(data=b"native-gemini-pcm", server_content=ServerContent(
            input_transcription=Transcription("Hello"), output_transcription=Transcription("Systems ")),
            session_resumption_update=handle), Msg.said("online. Ready."), Msg.turn_end())
        events = await asyncio.wait_for(collect_turn(self.bridge), 2)
        self.assertEqual(b"".join(e.data or b"" for e in events), b"kokoro-pcm"*2)
        self.assertEqual(self.tts.said, ["Systems online.", "Ready."])
        self.assertTrue(any(e.session_resumption_update is handle for e in events))
        self.assertTrue(any(e.server_content and e.server_content.input_transcription for e in events))
        self.assertTrue(events[-1].server_content.turn_complete)

    async def test_turn_end_waits_for_local_synthesis(self):
        self.tts.release.clear()
        self.live.put(Msg.said("Please wait."), Msg.turn_end())
        pending = asyncio.create_task(collect_turn(self.bridge))
        await asyncio.wait_for(self.tts.started.wait(), 1)
        self.assertFalse(pending.done())
        self.tts.release.set()
        events = await asyncio.wait_for(pending, 1)
        self.assertTrue(events[-1].server_content.turn_complete)
        self.assertEqual(events[-2].data, b"kokoro-pcm")

    async def test_reference_voice_keeps_pauses_in_one_synthesis_request(self):
        from core.speech_trace import TracedPCM

        self.bridge.continuous_voice = True
        synthesize = Mock()

        async def speak(text):
            synthesize(text)
            yield TracedPCM(b"\x02\x00", articulation=b"\x01\x00")

        self.tts.speak = speak
        self.live.put(Msg.said("Systems online. "), Msg.said(" Ready to proceed."))
        pending = asyncio.create_task(collect_turn(self.bridge))
        await asyncio.sleep(.05)
        synthesize.assert_not_called()
        self.live.put(Msg.turn_end())
        events = await asyncio.wait_for(pending, 1)
        synthesize.assert_called_once_with("Systems online. Ready to proceed.")
        pcm = next(event.data for event in events if event.data)
        self.assertEqual(pcm[:2].articulation, b"\x01\x00")

    async def test_reference_voice_starts_before_live_playback_ends(self):
        from google.genai.types import LiveServerContent, LiveServerMessage

        self.bridge.continuous_voice = True
        self.live.put(Msg.said("Systems online. "), Msg.said("Ready to proceed."),
                      LiveServerMessage(server_content=LiveServerContent(generation_complete=True)))
        pending = asyncio.create_task(collect_turn(self.bridge))
        await asyncio.wait_for(self.tts.started.wait(), 1)
        self.assertFalse(pending.done())
        self.live.put(Msg.turn_end())
        events = await asyncio.wait_for(pending, 1)
        self.assertEqual(self.tts.said, ["Systems online. Ready to proceed."])
        self.assertTrue(events[-1].server_content.turn_complete)

    async def test_prepared_greeting_uses_local_voice_and_finishes_playback(self):
        warmup_release = asyncio.Event()

        async def warmup(_log):
            await warmup_release.wait()

        self.tts.warmup.side_effect = warmup
        self.tts.has_local_clip = lambda text: text == "Good morning."
        self.bridge.start_warmup()
        self.bridge.speak_local("Good morning.")
        events = await asyncio.wait_for(collect_turn(self.bridge), 1)
        self.assertFalse(self.bridge._warmup_task.done())
        self.live.send_client_content.assert_not_awaited()
        self.assertEqual(self.tts.said, ["Good morning."])
        self.assertEqual([event.data for event in events if event.data], [b"kokoro-pcm"])
        self.assertTrue(events[-1].server_content.turn_complete)

    async def test_transcript_is_available_while_the_voice_is_loading(self):
        finish_warmup = asyncio.Event()

        async def warmup(_log):
            await finish_warmup.wait()

        self.tts.warmup.side_effect = warmup
        self.bridge.start_warmup()
        self.live.put(Msg.said("Systems "), Msg.said("online."), Msg.turn_end())
        stream = self.bridge.receive()
        while True:
            event = await asyncio.wait_for(anext(stream), 1)
            self.assertIsNone(event.data)
            self.assertFalse(event.server_content and event.server_content.turn_complete)
            if event.source_transcript is not None:
                break
        self.assertEqual(event.source_transcript, "Systems online.")
        self.assertEqual(self.tts.said, [])
        finish_warmup.set()
        events = [event async for event in stream]
        self.assertEqual(b"".join(e.data or b"" for e in events), b"kokoro-pcm")
        self.assertTrue(events[-1].server_content.turn_complete)

    async def test_failed_warmup_keeps_replies_available_and_avoids_retrying_each_phrase(self):
        self.tts.warmup.side_effect = RuntimeError("model files unavailable")
        self.bridge.start_warmup()
        for text in ("First reply.", "Second reply."):
            self.live.put(Msg.said(text), Msg.turn_end())
            events = await asyncio.wait_for(collect_turn(self.bridge), 1)
            self.assertEqual([e.source_transcript for e in events if e.source_transcript is not None], [text])
            self.assertFalse(any(e.data for e in events))
        self.tts.warmup.assert_awaited_once()
        self.assertEqual(self.tts.said, [])
        self.assertTrue(any("model files unavailable" in c.args[0] for c in self.log.call_args_list))

    async def test_tool_calls_are_not_blocked_by_synthesis(self):
        self.tts.release.clear()
        calls = ToolCall([FunctionCall("1", "read_file", {})])
        self.live.put(Msg.said("Checking. "), Msg(tool_call=calls))
        stream = self.bridge.receive()
        seen = []
        while not any(e.tool_call for e in seen):
            seen.append(await asyncio.wait_for(anext(stream), 1))
        self.assertFalse(any(e.data for e in seen))
        await self.bridge.send_tool_response(function_responses=[{"result": "ok"}])
        self.live.send_tool_response.assert_awaited_once()
        await stream.aclose()

    async def test_microphone_ptt_images_and_tools_delegate_to_same_live_session(self):
        await self.bridge.send_realtime_input(audio=b"microphone")
        await self.bridge.send_client_content(turns={"parts": [{"inline_data": "image"}]}, turn_complete=True)
        await self.bridge.flush_microphone()
        self.live.send_realtime_input.assert_any_await(audio=b"microphone")
        self.live.send_realtime_input.assert_any_await(audio_stream_end=True)
        self.live.send_client_content.assert_awaited_once()

    async def test_local_interruption_discards_pending_text_audio_and_old_turn(self):
        self.tts.release.clear()
        self.live.put(Msg.said("Old sentence. Another old sentence."), Msg.turn_end())
        old = asyncio.create_task(collect_turn(self.bridge))
        await asyncio.wait_for(self.tts.started.wait(), 1)
        # Source has completed; local synthesis is still active.
        self.bridge.interrupt()
        events = await asyncio.wait_for(old, 1)
        self.assertFalse(any(e.data for e in events))
        self.tts.release.set()
        self.live.put(Msg.said("New response."), Msg.turn_end())
        fresh = await asyncio.wait_for(collect_turn(self.bridge), 1)
        self.assertEqual(b"".join(e.data or b"" for e in fresh), b"kokoro-pcm")
        self.assertNotIn("Another old sentence.", self.tts.said)

    async def test_interruption_during_live_stream_drops_remaining_old_transcript(self):
        self.tts.release.clear()
        self.live.put(Msg.said("Old sentence. "))
        old = asyncio.create_task(collect_turn(self.bridge))
        await asyncio.wait_for(self.tts.started.wait(), 1)
        self.bridge.interrupt()
        await asyncio.wait_for(old, 1)
        self.tts.release.set()
        self.live.put(Msg.said("Old late text."), Msg.turn_end(), Msg.said("New response."), Msg.turn_end())
        fresh = await asyncio.wait_for(collect_turn(self.bridge), 1)
        self.assertEqual(b"".join(e.data or b"" for e in fresh), b"kokoro-pcm")
        self.assertNotIn("Old late text.", self.tts.said)

    async def test_server_interruption_resets_local_speech(self):
        self.tts.release.clear()
        self.live.put(Msg.said("Old. "))
        old = asyncio.create_task(collect_turn(self.bridge))
        await asyncio.wait_for(self.tts.started.wait(), 1)
        self.live.put(Msg(server_content=ServerContent(interrupted=True)))
        await asyncio.wait_for(old, 1)
        self.tts.interrupt.assert_called()

    async def test_voice_failure_is_reported_without_falling_back_to_native_audio(self):
        async def fail(text):
            raise RuntimeError("Kokoro failed")
            yield b""  # async generator contract
        self.tts.speak = fail
        self.live.put(Msg(data=b"native"), Msg.said("Hello."), Msg.turn_end())
        events = await asyncio.wait_for(collect_turn(self.bridge), 1)
        self.assertFalse(any(e.data for e in events))
        self.assertIn("Kokoro failed", self.log.call_args.args[0])

    async def test_native_audio_without_transcription_reports_the_problem(self):
        self.live.put(Msg(data=b"native"), Msg.turn_end())
        events = await asyncio.wait_for(collect_turn(self.bridge), 1)
        self.assertFalse(any(e.data for e in events))
        self.assertIn("without response text", self.log.call_args.args[0])

    async def test_disconnect_propagates_for_existing_reconnect_handling(self):
        self.live.put(RuntimeError("connection lost"))
        with self.assertRaisesRegex(RuntimeError, "connection lost"):
            await asyncio.wait_for(collect_turn(self.bridge), 1)

    async def test_world_cup_transcript_gaps_never_become_separate_synthesis_calls(self):
        pending = asyncio.create_task(collect_turn(self.bridge))
        self.live.put(Msg.said("Tickets for the World"))
        await asyncio.sleep(.2)
        self.assertEqual(self.tts.said, [])
        self.live.put(Msg.said(" Cup final are expected to be"))
        await asyncio.sleep(.2)
        self.assertEqual(self.tts.said, [])
        self.live.put(Msg.said(" quite costly."))
        await asyncio.wait_for(self.tts.started.wait(), .2)
        self.assertEqual(self.tts.said, ["Tickets for the World Cup final are expected to be quite costly."])
        self.assertFalse(pending.done())
        self.live.put(Msg.turn_end())
        await asyncio.wait_for(pending, 1)

    async def test_rapid_consecutive_responses_keep_order_without_repeating_old_text(self):
        for text in ("First response.", "Second response.", "Third response."):
            self.live.put(Msg.said(text), Msg.turn_end())
            events = await asyncio.wait_for(collect_turn(self.bridge), 1)
            said = [e.server_content.output_transcription.text for e in events if e.server_content and e.server_content.output_transcription]
            self.assertEqual(said, [text])
        self.assertEqual(self.tts.said, ["First response.", "Second response.", "Third response."])


def playback_class(**scope):
    tree = ast.parse((ROOT/"main.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UltronLive")
    cls.body = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name in ("interrupt", "_receive_audio", "_play_audio", "_run_opening_brief",
                               "_speak_briefing_part", "_send_startup_briefing",
                               "_show_pending_results", "_briefing_news_topic")]
    namespace = {"asyncio": asyncio, "np": np, "time": time, "datetime": datetime,
                 "print": Mock(), "traceback": __import__("traceback"),
                 "_clean_transcript": lambda x: x, "_is_repeat_chunk": lambda x, y: False,
                 "_REPEAT_MIN": 20, "outcome": outcome, "DEFAULT_BRIEF_TOPIC": "top world news today", **scope}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(ROOT/"main.py"), "exec"), namespace)
    return namespace["UltronLive"]


class PlaybackIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_processed_kokoro_pcm_reaches_selected_device_and_viseme_analyzer(self):
        live = LiveFixture()
        t = np.arange(7200)/24000
        dry = (0.3*np.sin(2*np.pi*200*t)).astype(np.float32)
        tts = KokoroTTS()
        # Use deterministic model output; the entire Kokoro adapter and real
        # DSP are exercised, as are main's actual receive/playback methods.
        tts._pipeline = lambda text, **kwargs: iter([(text, "", dry)])
        dsp = UltronVoice(config=tts.settings)
        expected = audio.to_pcm16(dsp.process_segment(dry))
        self.assertNotEqual(expected, audio.to_pcm16(dry))
        bridge = GeminiUltronSession(live, tts)
        self.addAsyncCleanup(bridge.close)
        live.put(Msg(data=b"NATIVE_AUDIO_MUST_NOT_PLAY", server_content=ServerContent(
            output_transcription=Transcription("Systems online."))), Msg.turn_end())
        await self._verify_playback(bridge, expected, "kokoro")

    async def test_deep_vocal_transforms_live_pcm_for_speaker_and_visemes(self):
        from core.deep_vocal import warp_pcm

        live = LiveFixture()
        t = np.arange(4800) / 24000
        dry = audio.to_pcm16(0.3 * np.sin(2 * np.pi * 200 * t))
        expected = warp_pcm(dry, 24000)
        self.assertNotEqual(expected, dry)
        self.assertEqual(len(expected), len(dry))
        self.assertEqual(warp_pcm(bytes(len(dry)), 24000), bytes(len(dry)))
        live.put(Msg(data=dry[:2400]), Msg(server_content=ServerContent(interrupted=True)), Msg.turn_end())
        live.put(Msg(data=dry, server_content=ServerContent(
            output_transcription=Transcription("Systems online."))), Msg.turn_end())
        await self._verify_playback(live, expected, "charon")

    async def test_reference_voice_uses_dry_signal_for_lips_and_wet_signal_for_echo(self):
        from core.speech_trace import TracedPCM

        live = LiveFixture()
        dry = bytes(2400)
        wet = b"\x00\x20" * 1200
        live.put(Msg.audio(TracedPCM(wet, articulation=dry)),
                 Msg.said("Systems online."), Msg.turn_end())
        await self._verify_playback(live, wet, "deep_vocal", mouth=dry)

    async def test_cinematic_christopher_reaches_speaker_visemes_and_echo_unchanged(self):
        from providers.tts_ultron_reference import UltronReferenceTTS
        from core.voice_profile_audio import ProfileAudio
        from core.voice_profiles import CHRISTOPHER_PROFILES
        from core.speech_trace import TracedPCM

        source = audio.to_pcm16(0.3 * np.sin(2 * np.pi * 180 * np.arange(7200) / 24000))
        processor = ProfileAudio(CHRISTOPHER_PROFILES["deep_vocal_metallic"], 24000)
        packets = processor.process(TracedPCM(source, articulation=source)) + processor.flush()
        expected = b"".join(packets)
        self.assertEqual(len(expected) // 2, round(len(source) / 2 / .65))
        live = LiveFixture()
        provider = UltronReferenceTTS({"profile": "deep_vocal_metallic"})

        async def stream():
            yield {"type": "audio", "data": b"encoded-christopher"}

        bridge = GeminiUltronSession(live, provider)
        self.addAsyncCleanup(bridge.close)
        live.put(Msg(data=b"NATIVE_AUDIO_MUST_NOT_PLAY"), Msg.said("Systems online."), Msg.turn_end())
        with patch("edge_tts.Communicate", return_value=SimpleNamespace(stream=stream)), \
             patch("providers.tts_ultron_reference._decode_and_warp", return_value=(source, source)):
            await self._verify_playback(bridge, expected, "deep_vocal_metallic", mouth=expected,
                                        text_visemes=False)

    async def test_search_panel_waits_for_completed_playback(self):
        live = LiveFixture()
        pcm = bytes(9600)
        live.put(Msg.said("Here are the headlines."), Msg.audio(pcm))
        await self._verify_playback(live, pcm, "deep_vocal", panel=("NEWS", "Test headline."))

    async def _verify_playback(self, session, expected, profile, mouth=None, panel=None, text_visemes=True):
        written, analyzed = [], []
        done = asyncio.Event()
        loop = asyncio.get_running_loop()
        def write(pcm):
            written.append(pcm)
            if sum(map(len, written)) >= len(expected):
                loop.call_soon_threadsafe(done.set)
        stream = SimpleNamespace(start=Mock(), write=write, stop=Mock(), close=Mock(), latency=0.02)
        output = Mock(return_value=stream)
        def visemes(samples, sr):
            analyzed.append(samples.tobytes())
            return []
        app = playback_class(sd=SimpleNamespace(RawOutputStream=output),
            audio_devices=SimpleNamespace(resolve=lambda name, kind: 7), get_output_device=lambda: "chosen-speaker",
            RECEIVE_SAMPLE_RATE=24000, CHANNELS=1, CHUNK_SIZE=1024, _TAIL_MARGIN=0.1,
            _VIS_HOP=480, _CURSOR_SLACK=0.1, _FIRST_SOUND=0.02,
            _pcm_visemes=visemes, _pcm_level=lambda pcm: 0.1)()
        app.session = session
        app._ultron_voice = profile
        app._clear_stall = Mock()
        app.ui = SimpleNamespace(write_log=Mock(), set_audio_level=Mock(), show_content=Mock())
        app._interrupted = False
        app._turn_done_event = asyncio.Event()
        app._playback_done = asyncio.Event()
        app._pending_results = [panel] if panel else []
        app._visemes = SimpleNamespace(feed_text=Mock(), reset=Mock())
        app._dashboard = None
        app._session_log = []
        app._last_out_logged = ""
        app._asst_name = "ULTRON"
        app._vision_close_pending = False
        app.audio_in_queue = asyncio.Queue()
        app._out_latency = 0.02
        app._play_cursor = 0.0
        app.set_speaking = Mock()
        app._echo = SimpleNamespace(note_output=Mock())
        app._engine = None
        tasks = [asyncio.create_task(app._receive_audio()), asyncio.create_task(app._play_audio())]
        try:
            await asyncio.wait_for(done.wait(), 3)
            self.assertEqual(b"".join(written), expected)
            self.assertEqual(b"".join(analyzed), expected if mouth is None else mouth)
            self.assertEqual(b"".join(c.args[0].tobytes() for c in app._echo.note_output.call_args_list),
                             expected)
            output.assert_called_once_with(samplerate=24000, channels=1, dtype="int16", blocksize=1024, device=7)
            if panel:
                app.ui.show_content.assert_not_called()
                session.put(Msg.turn_end())
                await asyncio.wait_for(app._playback_done.wait(), 1)
                app.ui.show_content.assert_called_once_with(*panel)
                self.assertGreaterEqual(time.time(), app._playback_end)
                app.set_speaking.assert_called_with(False)
            else:
                if text_visemes:
                    app._visemes.feed_text.assert_called_with("Systems online.")
                else:
                    app._visemes.feed_text.assert_not_called()
                messages = [call.args[0] for call in app.ui.write_log.call_args_list]
                self.assertEqual([line for line in messages if line.startswith("ULTRON:")],
                                 ["ULTRON: Systems online."])
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


class OpeningBriefTests(unittest.IsolatedAsyncioTestCase):
    async def test_deep_vocal_greets_before_news_and_previous_recap(self):
        release_news = threading.Event()
        self.addCleanup(release_news.set)

        def fetch(_):
            release_news.wait(3)
            return ["One headline", "Another headline"], "Full news list"

        app = playback_class(pop_last_session=lambda: {"summary": "We discussed the project.",
                                                       "language": "English"}, _fetch_news_sync=fetch)()
        app.session = LiveFixture()
        prepared = asyncio.Queue()
        app.session.speak_local = prepared.put_nowait
        app.session.tts = object()
        app._ultron_voice = "deep_vocal"
        app._asst_name = "ULTRON"
        app._awake = app._startup_brief_active = True
        app._playback_done = asyncio.Event()
        app._turn_done_event = asyncio.Event()
        app._pending_results = []
        app._routines = None
        app.ui = SimpleNamespace(muted=False, set_state=Mock(), write_log=Mock(), show_content=Mock())

        task = asyncio.create_task(app._run_opening_brief({}))
        self.addAsyncCleanup(self._stop_task, task)
        lines = await asyncio.wait_for(prepared.get(), 2)
        self.assertRegex(await anext(lines), r"^Good (morning|afternoon|evening), sir\.")
        self.assertFalse(release_news.is_set())
        release_news.set()
        self.assertIn("One headline. Another headline.", await anext(lines))
        self.assertIn("We discussed the project.", await anext(lines))
        with self.assertRaises(StopAsyncIteration):
            await anext(lines)
        app.ui.show_content.assert_not_called()
        app._playback_done.set()
        await asyncio.wait_for(task, 2)
        app.session.send_client_content.assert_not_awaited()
        app.ui.show_content.assert_called_once_with("NEWS — top world news today", "Full news list")
        app.ui.set_state.assert_called_once_with("LISTENING")

    async def test_listening_waits_for_both_parts_and_ignores_remembered_language(self):
        app = playback_class(
            load_memory=lambda: {"identity": {"language": {"value": "Spanish"}}},
            pop_last_session=lambda: None, _fetch_news_sync=lambda _: (["Test headline."], "Test headline."))()
        app.session = LiveFixture()
        app._ultron_voice = None
        app._awake = app._startup_brief_active = True
        app._playback_done = asyncio.Event()
        app._turn_done_event = asyncio.Event()
        app._pending_results = []
        app._routines = None
        app.ui = SimpleNamespace(muted=False, set_state=Mock(), write_log=Mock(), show_content=Mock())
        sent = asyncio.Queue()

        async def send(*, turns, turn_complete):
            sent.put_nowait(turns["parts"][0]["text"])

        app.session.send_client_content.side_effect = send
        task = asyncio.create_task(app._run_opening_brief({"options": {"news": True}}))
        self.addAsyncCleanup(self._stop_task, task)
        greeting = await asyncio.wait_for(sent.get(), 1)
        self.assertIn("English", greeting)
        self.assertNotIn("Spanish", greeting)
        app._turn_done_event.set()  # the model finished, while PCM is still playing
        await asyncio.sleep(.03)
        self.assertTrue(sent.empty())
        app.ui.set_state.assert_not_called()
        app._playback_done.set()
        headlines = await asyncio.wait_for(sent.get(), 1)
        self.assertIn("English", headlines)
        self.assertIn("Test headline.", headlines)
        app.ui.set_state.assert_not_called()
        app.ui.show_content.assert_not_called()
        app._playback_done.set()
        await asyncio.wait_for(task, 1)
        app.ui.set_state.assert_called_once_with("LISTENING")
        app.ui.show_content.assert_called_once_with("NEWS — top world news today", "Test headline.")

    @staticmethod
    async def _stop_task(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    def test_opening_brief_claim_prevents_duplicate_scheduler_dispatch(self):
        from core.routines.engine import RoutineEngine

        with tempfile.TemporaryDirectory() as directory:
            host = SimpleNamespace(ready=lambda: True, builtin=Mock())
            engine = RoutineEngine(Path(directory) / "routines.json", host, autostart=False)
            engine.add("Opening briefing", "builtin", builtin="briefing", trigger={"type": "startup"})
            claimed = engine.session_started(True, take_startup_builtin="briefing")
            self.assertEqual(claimed["builtin"], "briefing")
            engine.tick()
            host.builtin.assert_not_called()
            self.assertIsNone(engine.session_started(True, take_startup_builtin="briefing"))


class ModeRoutingTests(TemporaryConfig, unittest.IsolatedAsyncioTestCase):
    async def test_missing_ultron_provider_keeps_live_transcript_and_tools(self):
        cm.save_providers(mode="gemini_ultron", ultron_voice="kokoro")
        live = LiveFixture()

        @asynccontextmanager
        async def connect(**kwargs):
            yield live

        client = Mock(return_value=SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=connect))))
        app = startup_class(genai=SimpleNamespace(Client=client))()
        app.ui = SimpleNamespace(write_log=Mock())
        app._enhanced_live = False
        app.interrupt = Mock()
        app._engine_caps = None
        calls = ToolCall([FunctionCall("1", "read_file", {})])
        with patch("providers.registry.build", side_effect=RuntimeError("Kokoro is not installed")):
            async with app._open_session("test-live", {}) as session:
                live.put(Msg(tool_call=calls), Msg(data=b"native"), Msg.said("Text reply."), Msg.turn_end())
                events = await asyncio.wait_for(collect_turn(session), 1)
        self.assertTrue(any(e.tool_call is calls for e in events))
        self.assertTrue(any(e.source_transcript == "Text reply." for e in events))
        self.assertFalse(any(e.data for e in events))
        self.assertIn("Kokoro is not installed", app.ui.write_log.call_args.args[0])

    async def test_new_mode_is_persisted_and_opens_bridge_using_existing_live_llm(self):
        cm.save_provider_mode("gemini_ultron")
        self.assertEqual(cm.get_provider_mode(), "gemini_ultron")
        cm.save_providers(mode="gemini_ultron", ultron_voice="kokoro")
        self.assertEqual(cm.get_provider_mode(), "gemini_ultron")
        live = LiveFixture()
        @asynccontextmanager
        async def connect(**kwargs):
            yield live
        factory = Mock(return_value=SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=connect))))
        app = startup_class(genai=SimpleNamespace(Client=factory))()
        app.ui = SimpleNamespace(write_log=Mock())
        app._enhanced_live = False
        app.interrupt = Mock()
        app._engine_caps = app._resolve_engine_caps()
        with patch("providers.registry.build", wraps=__import__("providers.registry", fromlist=["build"]).build) as build, \
             patch("providers.tts_kokoro.KokoroTTS.warmup", new=AsyncMock()):
            async with app._open_session("existing-live-model", {}) as session:
                self.assertIsInstance(session, GeminiUltronSession)
                self.assertIs(session.live, live)
                self.assertEqual(session.tts.voice, "am_michael")
                self.assertTrue(session.tts.settings["enabled"])
                self.assertIs(app._engine, session)
            self.assertEqual(build.call_args.args[0], "kokoro")
        self.assertIsNone(app._engine)
        self.assertEqual(cm.get_gemini_key(), fixture()["gemini_api_key"])

    async def test_upgraded_ultron_mode_uses_christopher_without_loading_kokoro(self):
        cm.save_provider_mode("gemini_ultron")
        live = LiveFixture()

        @asynccontextmanager
        async def connect(**kwargs):
            yield live

        client = Mock(return_value=SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=connect))))
        app = startup_class(genai=SimpleNamespace(Client=client))()
        app.ui = SimpleNamespace(write_log=Mock())
        app._enhanced_live = False
        app._engine_caps = None
        app.interrupt = Mock()
        tts = TTSFixture()
        with patch("providers.registry.build", side_effect=AssertionError("Kokoro should not load")) as build, \
             patch("providers.tts_ultron_reference.UltronReferenceTTS", return_value=tts):
            async with app._open_session("test-live", {}) as session:
                self.assertIs(session.live, live)
                self.assertEqual(app._ultron_voice, "deep_vocal")
                live.put(Msg(data=b"native PCM"), Msg.said("Systems ready."), Msg.turn_end())
                events = await asyncio.wait_for(collect_turn(session), 1)
        self.assertEqual(tts.said, ["Systems ready."])
        self.assertEqual([e.data for e in events if e.data], [b"kokoro-pcm"])
        build.assert_not_called()

    async def test_reference_voice_uses_the_upstream_speakers_rate_and_pitch(self):
        from providers.tts_ultron_reference import UltronReferenceTTS

        async def stream():
            yield {"type": "audio", "data": b"compressed"}

        with patch("providers.tts_ultron_reference.find_spec", return_value=True), \
             patch("edge_tts.Communicate", return_value=SimpleNamespace(stream=stream)) as communicate, \
             patch("providers.tts_ultron_reference._decode_and_warp",
                   return_value=(b"\x01\x00", b"\x02\x00")) as decode:
            tts = UltronReferenceTTS()
            packets = [p async for p in tts.speak("Systems ready.")]
            self.assertEqual(packets, [b"\x01\x00"])
            self.assertEqual(packets[0].articulation, b"\x02\x00")
            communicate.assert_called_once_with("Systems ready.", "en-US-ChristopherNeural",
                                                rate="+15%", pitch="-18Hz")
            self.assertEqual([p async for p in tts.speak("नमस्ते।")], [b"\x01\x00"])
            communicate.assert_called_with("नमस्ते।", "hi-IN-MadhurNeural", rate="+15%", pitch="-15Hz")
            self.assertEqual(decode.call_count, 2)

    async def test_metallic_profile_uses_existing_live_bridge_and_christopher_provider(self):
        cm.save_providers(mode="gemini_ultron", ultron_voice="deep_vocal_metallic")
        live = LiveFixture()

        @asynccontextmanager
        async def connect(**kwargs):
            yield live

        client = Mock(return_value=SimpleNamespace(aio=SimpleNamespace(live=SimpleNamespace(connect=connect))))
        app = startup_class(genai=SimpleNamespace(Client=client))()
        app.ui = SimpleNamespace(write_log=Mock())
        app._enhanced_live = False
        app._engine_caps = None
        app.interrupt = Mock()
        tts = TTSFixture()
        with patch("providers.registry.build", side_effect=AssertionError("Do not switch providers")), \
             patch("providers.tts_ultron_reference.UltronReferenceTTS", return_value=tts) as factory:
            async with app._open_session("same-live-model", {}) as session:
                self.assertIs(session.live, live)
                self.assertEqual(app._ultron_voice, "deep_vocal_metallic")
                live.put(Msg(data=b"native PCM"), Msg.said("Systems ready."), Msg.turn_end())
                events = await asyncio.wait_for(collect_turn(session), 1)
        factory.assert_called_once_with({"profile": "deep_vocal_metallic"})
        self.assertEqual(tts.said, ["Systems ready."])
        self.assertEqual([e.data for e in events if e.data], [b"kokoro-pcm"])

    async def test_reference_voice_streams_pcm_with_dry_audio_aligned(self):
        from providers.tts_ultron_reference import UltronReferenceTTS, _decode_and_warp

        data = (ROOT / "providers/voice_assets/morning-news.mp3").read_bytes()
        release_tail = asyncio.Event()

        async def stream():
            yield {"type": "audio", "data": data[:10_080]}
            await release_tail.wait()
            yield {"type": "audio", "data": data[10_080:]}

        tts = UltronReferenceTTS()
        with patch("edge_tts.Communicate", return_value=SimpleNamespace(stream=stream)) as communicate:
            async with aclosing(tts.speak("Live reply.")) as audio_stream:
                first = await asyncio.wait_for(anext(audio_stream), 2)
                self.assertTrue(first)
                release_tail.set()
                packets = [first] + [packet async for packet in audio_stream]
            communicate.assert_called_once()
        wet, dry = _decode_and_warp(data)
        self.assertEqual(sum(map(len, packets)), len(wet))
        self.assertEqual(b"".join(piece.articulation for piece in packets), dry)

    def test_reference_voice_bass_goes_quiet_between_words(self):
        from core.deep_vocal import warp_samples
        from providers.tts_ultron_reference import _voice_for

        signal = np.zeros(4800, dtype=np.float32)
        signal[100:1000] = 0.2 * np.sin(np.arange(900) * 0.13)
        signal[3200:4400] = signal[100:1300].copy()
        self.assertGreater(np.max(np.abs(warp_samples(signal, 24000)[1800:2700])), .01)
        clean = warp_samples(signal, 24000, quiet_pauses=True)
        np.testing.assert_array_equal(clean[1800:2700], np.zeros(900))
        self.assertGreater(np.max(np.abs(clean[:1000])), .1)
        self.assertEqual(_voice_for("I heard haan and nahi in that clip.")[0],
                         "en-US-ChristopherNeural")
