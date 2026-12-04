"""Keep the Live conversation; replace only its audible output with Kokoro.

Native-audio Live models require AUDIO responses. Their output transcription
provides the response text: https://ai.google.dev/gemini-api/docs/live-api/capabilities
Native PCM is NEVER forwarded. Text goes through KokoroTTS (and UltronVoice),
then back through Msg.audio into main.py's original queue/device/viseme path.
Microphone input, tools, images and session resumption stay on the same Live
session. No second LLM, Whisper instance or conversation history is created.
"""
from __future__ import annotations

import asyncio
import threading
import time

from .base import Msg
from .engine_pipeline import _speakable
from core.speech_text import SpeechSegmenter
from core.speech_trace import SpeechTrace, TracedPCM


class GeminiUltronSession:
    def __init__(self, live, tts, *, log=print, on_interrupt=None):
        self.live = live
        self.tts = tts
        self.log = log
        self.on_interrupt = on_interrupt
        self.loop = asyncio.get_running_loop()
        self.thread = threading.get_ident()
        self.events = asyncio.Queue()
        self.jobs = asyncio.Queue()
        self.epoch = 0
        self.pending = ""
        self.source_active = False
        self.drop_turn = False
        self.closed = False
        self.reader = None
        self.speaker = None
        self.speech = None
        self._has_text = False
        self._has_native_audio = False
        from core.ultron_voice import DEFAULTS
        self.latency = dict(DEFAULTS["latency"])
        self.latency.update(getattr(tts, "settings", {}).get("latency", {}))
        self.partial_timer = None
        self.first_phrase_queued = False
        self.metrics = {}
        self.segmenter = SpeechSegmenter(self.latency["first_phrase_chars"], self.latency["phrase_chars"], self.latency["min_words"])

    def _trace(self):
        if "trace" not in self.metrics:
            self.metrics["trace"] = SpeechTrace(self.latency.get("trace_enabled", True))
        return self.metrics["trace"]

    async def send_realtime_input(self, **kwargs):
        return await self.live.send_realtime_input(**kwargs)

    async def send_client_content(self, **kwargs):
        return await self.live.send_client_content(**kwargs)

    async def send_tool_response(self, **kwargs):
        return await self.live.send_tool_response(**kwargs)

    async def flush_microphone(self, sample_rate=16000):
        # Main calls this on push-to-talk release when an engine is installed.
        # Hearing still belongs to Live: finalize its stream, never invoke STT.
        await self.live.send_realtime_input(audio_stream_end=True)
        return ""

    async def warmup(self):
        try:
            await self.tts.warmup(self.log)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.log(f"SYS: Kokoro / ULTRON warmup failed: {exc}. Native Gemini audio remains muted.")

    def _emit(self, event):
        self.events.put_nowait((self.epoch, event))

    def _queue_text(self, text):
        text = _speakable(text)
        if text:
            self.metrics.setdefault("tts_feed", time.perf_counter())
            segment = self.metrics.get("segments", 0)
            self.metrics["segments"] = segment+1
            if "last_transcript_at" in self.metrics:
                self._trace().mark("phrase_last_transcript", at=self.metrics["last_transcript_at"],
                                   segment=segment, update=self.metrics["transcript_updates"])
            self._trace().mark("phrase_ready", segment=segment, characters=len(text), words=len(text.split()))
            self.jobs.put_nowait((self.epoch, text, self.metrics, segment))
            self.first_phrase_queued = True

    def _cancel_timer(self):
        if self.partial_timer is not None:
            self.partial_timer.cancel()
            self.partial_timer = None

    def _flush_partial(self):
        self.partial_timer = None
        for phrase in self.segmenter.ready(idle=True):
            self._queue_text(phrase)
        self.pending = self.segmenter.buffer

    def _feed_text(self, text):
        now = time.perf_counter()
        self._trace().mark_once("gemini_response_start", observed_from="output_transcription")
        if "first_text" not in self.metrics:
            self._trace().mark("first_transcript_received", at=now)
        self.metrics.setdefault("first_text", now)
        self.metrics["last_transcript_at"] = now
        self.metrics["transcript_updates"] = self.metrics.get("transcript_updates", 0)+1
        self._trace().mark("transcript_received", at=now, characters=len(text), update=self.metrics["transcript_updates"])
        self._cancel_timer()
        for phrase in self.segmenter.feed(text):
            self._queue_text(phrase)
        self.pending = self.segmenter.buffer
        if self.pending:
            punctuated = self.pending.rstrip().endswith(tuple('.!?…"\u201d\u2019'))
            delay = self.latency.get("punctuation_grace_ms", 20) if punctuated else self.latency["flush_ms"]
            self.partial_timer = self.loop.call_later(delay/1000, self._flush_partial)

    def interrupt(self):
        """Safe from the Qt thread as well as the asyncio session thread."""
        if self.closed:
            return
        if threading.get_ident() == self.thread:
            self._cancel_speech()
        else:
            self.loop.call_soon_threadsafe(self._cancel_speech)

    def _cancel_speech(self):
        if self.closed:
            return
        self.epoch += 1
        self.drop_turn = self.source_active
        self.pending = ""
        self.segmenter.reset()
        self._cancel_timer()
        self.first_phrase_queued = False
        if "trace" in self.metrics:
            self.metrics["trace"].mark("interrupted")
            self.loop.create_task(asyncio.to_thread(self.metrics["trace"].save))
        self.metrics = {}
        self._has_text = self._has_native_audio = False
        self.tts.interrupt()
        if self.speech is not None:
            self.speech.cancel()
        for queue in (self.events, self.jobs):
            while not queue.empty():
                queue.get_nowait()
        # Stale queued text, PCM and end markers belong to the previous epoch.
        # Release main.py's interrupted flag even if Live finished its source
        # turn earlier and we were still synthesizing/playing local speech.
        self._emit(Msg.turn_end())

    def _start(self):
        if self.reader is None:
            self.reader = asyncio.create_task(self._read_live(), name="ultron-live-reader")
            self.speaker = asyncio.create_task(self._speak_jobs(), name="ultron-kokoro-speaker")

    async def receive(self):
        self._start()
        while not self.closed:
            epoch, event = await self.events.get()
            if epoch != self.epoch:
                continue
            if isinstance(event, Exception):
                raise event
            yield event
            if event.server_content and event.server_content.turn_complete:
                return

    async def _read_live(self):
        try:
            while not self.closed:
                async for response in self.live.receive():
                    sc = response.server_content
                    if sc and getattr(sc, "interrupted", False):
                        # Main's interrupt drains playback and resets its viseme
                        # timeline; it calls our interrupt hook in turn.
                        if self.on_interrupt is not None:
                            self.on_interrupt()
                        else:
                            self.interrupt()
                        self.drop_turn = False  # server acknowledged the cut
                        self.source_active = False
                        continue
                    dropped = self.drop_turn
                    # Intentionally do not copy response.data or model-turn
                    # inline audio. Only Kokoro can emit Msg.audio in this mode.
                    if response.data:
                        if not self._has_native_audio:
                            self._trace().mark_once("gemini_response_start", observed_from="native_audio")
                        self.source_active = True
                        self._has_native_audio = True
                    if response.session_resumption_update:
                        self._emit(Msg(session_resumption_update=response.session_resumption_update))
                    if sc:
                        heard = sc.input_transcription
                        if heard and heard.text:
                            self._emit(Msg.heard(heard.text))
                        said = sc.output_transcription
                        if said and said.text and not self.drop_turn:
                            self.source_active = True
                            self._has_text = True
                            self._feed_text(said.text)
                        if sc.turn_complete:
                            self._cancel_timer()
                            if not self.drop_turn:
                                for phrase in self.segmenter.flush():
                                    self._queue_text(phrase)
                                self.metrics["source_end"] = time.perf_counter()
                                self._trace().mark("gemini_turn_end")
                                self.jobs.put_nowait((self.epoch, None, self.metrics, -1))
                                if self._has_native_audio and not self._has_text:
                                    self.log("SYS: Gemini returned audio without response text; ULTRON cannot speak it. Check output transcription. Native audio remains muted.")
                            self.pending = ""
                            self.segmenter.reset()
                            self.source_active = self.drop_turn = False
                            self._has_text = self._has_native_audio = False
                            self.first_phrase_queued = False
                            self.metrics = {}
                    if response.tool_call and not dropped:
                        # Tools stay responsive while Kokoro speaks. Never put a
                        # tool request behind a local speech-completion barrier.
                        for phrase in self.segmenter.flush():
                            self._queue_text(phrase)
                        self.pending = ""
                        self._cancel_timer()
                        self._emit(Msg(tool_call=response.tool_call))
                # The SDK receive iterator ends at each Live turn. Main used
                # to reopen it; our pump does the same, without waiting on TTS.
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._emit(exc)

    async def _synthesize(self, epoch, text, metrics, segment):
        self._emit(Msg.said(text))  # text visemes immediately before its audio
        trace = metrics["trace"]
        trace.mark("tts_job_start", segment=segment)
        stream = (self.tts.speak(text, trace=trace, segment_id=segment)
                  if getattr(self.tts, "supports_trace", False) else self.tts.speak(text))
        try:
            async for pcm in stream:
                if epoch != self.epoch or self.closed:
                    return
                if pcm:
                    metrics.setdefault("first_pcm", time.perf_counter())
                    trace.mark_once("pcm_delivered", identity=segment, segment=segment)
                    self._emit(Msg.audio(TracedPCM(pcm, trace, segment)))
        finally:
            await stream.aclose()

    async def _speak_jobs(self):
        try:
            while not self.closed:
                epoch, text, metrics, segment = await self.jobs.get()
                if epoch != self.epoch:
                    continue
                if text is None:
                    metrics["trace"].mark("synthesis_complete")
                    self.loop.create_task(asyncio.to_thread(metrics["trace"].save))
                    if "first_pcm" in metrics:
                        self.log(
                            f"SYS: ULTRON timing: first text to PCM "
                            f"{(metrics['first_pcm']-metrics['first_text'])*1000:.0f} ms; "
                            f"PCM vs Live turn end {(metrics['first_pcm']-metrics['source_end'])*1000:+.0f} ms.")
                    self._emit(Msg.turn_end())
                    continue
                self.speech = asyncio.create_task(self._synthesize(epoch, text, metrics, segment))
                try:
                    await self.speech
                except asyncio.CancelledError:
                    if self.closed or asyncio.current_task().cancelling():
                        raise
                    # Only the child was cancelled by an interruption.
                except Exception as exc:
                    self.log(f"SYS: Kokoro / ULTRON speech failed: {exc}. Native Gemini audio remains muted.")
                finally:
                    self.speech = None
        except asyncio.CancelledError:
            raise

    async def close(self):
        self.closed = True
        self._cancel_timer()
        self.tts.interrupt()
        tasks = [t for t in (self.reader, self.speaker, self.speech) if t is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
