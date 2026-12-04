"""Keep the Live conversation and synthesize its audible output separately.

Native-audio Live models require AUDIO responses. Their output transcription
provides the response text: https://ai.google.dev/gemini-api/docs/live-api/capabilities
Native PCM is discarded. Text goes through the selected TTS provider,
then back through Msg.audio into main.py's original queue/device/viseme path.
Microphone input, tools, images and session resumption stay on the same Live
session. No second LLM, Whisper instance or conversation history is created.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
import threading
import time

from .base import Msg, ServerContent
from .engine_pipeline import _speakable
from core.speech_text import SpeechSegmenter
from core.speech_trace import SpeechTrace, TracedPCM


class GeminiUltronSession:
    def __init__(self, live, tts, *, log=print, on_interrupt=None):
        self.live = live
        self.tts = tts
        self.continuous_voice = getattr(tts, "speak_continuously", False)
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
        self._warmup_task = None
        self._voice_failed = False
        self._transcript: list[str] = []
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

    def speak_local(self, text: str | AsyncGenerator[str, None]) -> None:
        """Queue prepared speech with one completion marker for the whole sequence."""
        self._start()
        metrics = {"trace": SpeechTrace(False)}
        segment = 0
        self.jobs.put_nowait((self.epoch, text, metrics, segment))
        self.jobs.put_nowait((self.epoch, None, metrics, -1))

    async def flush_microphone(self, sample_rate=16000):
        # Main calls this on push-to-talk release when an engine is installed.
        # Hearing still belongs to Live: finalize its stream, never invoke STT.
        await self.live.send_realtime_input(audio_stream_end=True)
        return ""

    def start_warmup(self):
        if callable(getattr(self.tts, "warmup", None)) and self._warmup_task is None:
            self._warmup_task = self.loop.create_task(self._warm_voice(), name="ultron-voice-warmup")

    async def _warm_voice(self):
        if getattr(self.tts, "warmed", False):
            return
        self.log("SYS: Loading the ULTRON voice. You can follow replies in the activity log while it loads.")
        try:
            await self.tts.warmup(self.log)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._voice_failed = True
            self.log(f"ERR: Could not load the ULTRON voice ({exc}). Replies are available in the activity log.")
        else:
            self.log("SYS: ULTRON voice ready.")

    async def warmup(self):
        self.start_warmup()
        if self._warmup_task is not None:
            await asyncio.shield(self._warmup_task)

    def _emit(self, event):
        self.events.put_nowait((self.epoch, event))

    def _queue_text(self, text, source=None):
        if self.tts is None or self._voice_failed:
            return
        text = _speakable(text)
        if text:
            self.metrics.setdefault("tts_feed", time.perf_counter())
            segment = self.metrics.get("segments", 0)
            self.metrics["segments"] = segment+1
            if source is not None:
                self._trace().mark("phrase_last_transcript", at=source[0],
                                   segment=segment, update=source[1])
            self._trace().mark("phrase_ready", segment=segment, characters=len(text), words=len(text.split()))
            self.jobs.put_nowait((self.epoch, text, self.metrics, segment))
            self.first_phrase_queued = True

    def _queue_phrases(self, phrases):
        for phrase, source in zip(phrases, self.segmenter.ready_sources):
            self._queue_text(phrase, source)

    def _cancel_timer(self):
        if self.partial_timer is not None:
            self.partial_timer.cancel()
            self.partial_timer = None

    def _flush_partial(self):
        self.partial_timer = None
        self._queue_phrases(self.segmenter.ready(idle=True))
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
        if self.continuous_voice:
            return
        self._cancel_timer()
        self._queue_phrases(self.segmenter.feed(text, source=(now, self.metrics["transcript_updates"])))
        self.pending = self.segmenter.buffer
        if self.pending:
            punctuated = self.pending.rstrip().endswith(tuple('.!?…"\u201d\u2019,;:—'))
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
        self._transcript.clear()
        self._cancel_timer()
        self.first_phrase_queued = False
        if "trace" in self.metrics:
            self.metrics["trace"].mark("interrupted")
            self.loop.create_task(asyncio.to_thread(self.metrics["trace"].save))
        self.metrics = {}
        self._has_text = self._has_native_audio = False
        interrupt_voice = getattr(self.tts, "interrupt", None)
        if interrupt_voice is not None:
            interrupt_voice()
        if self.speech is not None:
            self.speech.cancel()
        for queue in (self.events, self.jobs):
            while not queue.empty():
                queue.get_nowait()
        # Stale queued text, PCM and end markers belong to the previous epoch.
        # Release main.py's interrupted flag even if Live finished its source
        # turn earlier and we were still synthesizing/playing local speech.
        self._finish_playback()

    def _finish_playback(self):
        self._emit(Msg(server_content=ServerContent(turn_complete=True), playback_only=True))

    def _start(self):
        if self.reader is None:
            self.reader = asyncio.create_task(self._read_live(), name="ultron-live-reader")
            if self.tts is not None:
                self.speaker = asyncio.create_task(self._speak_jobs(), name="ultron-speaker")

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
                    # inline audio. Only the selected TTS provider emits PCM.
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
                            if not self._transcript:
                                self._emit(Msg())  # Live has answered the watchdog.
                            self._transcript.append(said.text)
                            if self.tts is not None and not self._voice_failed:
                                self._feed_text(said.text)
                        if self.continuous_voice and not self.drop_turn and getattr(sc, "generation_complete", False):
                            # Generation can finish seconds before the server's
                            # simulated playback ends. The clip can start now.
                            self._trace().mark("gemini_generation_complete")
                            self._flush_text()
                        if sc.turn_complete:
                            self._cancel_timer()
                            if not self.drop_turn:
                                self._emit(Msg(server_content=ServerContent(),
                                               source_transcript="".join(self._transcript)))
                                self._flush_text()
                                if self.tts is None:
                                    self._finish_playback()
                                else:
                                    self.metrics["source_end"] = time.perf_counter()
                                    self._trace().mark("gemini_turn_end")
                                    self.jobs.put_nowait((self.epoch, None, self.metrics, -1))
                                if self._has_native_audio and not self._has_text:
                                    self.log("SYS: Gemini returned audio without response text; ULTRON cannot speak it. Check output transcription. Native audio remains muted.")
                            self.pending = ""
                            self._transcript.clear()
                            self.segmenter.reset()
                            self.source_active = self.drop_turn = False
                            self._has_text = self._has_native_audio = False
                            self.first_phrase_queued = False
                            self.metrics = {}
                    if response.tool_call and not dropped:
                        # Tools stay responsive while the voice speaks. Never put a
                        # tool request behind a local speech-completion barrier.
                        self._flush_text()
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

    def _flush_text(self):
        if self.continuous_voice:
            start = self.metrics.get("queued_text_parts", 0)
            self.metrics["queued_text_parts"] = len(self._transcript)
            source = (self.metrics.get("last_transcript_at"), self.metrics.get("transcript_updates"))
            self._queue_text("".join(self._transcript[start:]), source if source[0] is not None else None)
        else:
            self._queue_phrases(self.segmenter.flush())

    async def _synthesize(self, epoch, text, metrics, segment):
        trace = metrics["trace"]
        trace.mark("tts_job_start", segment=segment)
        has_local_clip = getattr(self.tts, "has_local_clip", None)
        if self._warmup_task is not None and not (has_local_clip and has_local_clip(text)):
            warming = not self._warmup_task.done()
            await asyncio.shield(self._warmup_task)
            if warming:
                trace.mark("voice_ready_for_phrase", segment=segment)
        if self._voice_failed or epoch != self.epoch:
            return
        stream = (self.tts.speak(text, trace=trace, segment_id=segment)
                  if getattr(self.tts, "supports_trace", False) else self.tts.speak(text))
        started = False
        try:
            async for pcm in stream:
                if epoch != self.epoch or self.closed:
                    return
                if pcm:
                    articulation = getattr(pcm, "articulation", None)
                    if not started and articulation is None:
                        event = Msg.said(text)
                        event.playback_only = True
                        self._emit(event)
                        started = True
                    metrics.setdefault("first_pcm", time.perf_counter())
                    trace.mark_once("pcm_delivered", identity=segment, segment=segment)
                    self._emit(Msg.audio(TracedPCM(pcm, trace, segment, articulation=articulation)))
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
                    if "first_pcm" in metrics and "first_text" in metrics:
                        durations = metrics["trace"].first_phrase_summary()["durations_ms"]
                        first_pcm_ms = durations["first_text_to_pcm_ms"]
                        signed_end_ms = durations["pcm_minus_live_turn_end_ms"]
                        if first_pcm_ms is None:  # tracing can be disabled
                            first_pcm_ms = (metrics['first_pcm']-metrics['first_text'])*1000
                            signed_end_ms = (metrics['first_pcm']-metrics['source_end'])*1000
                        self.log(
                            f"SYS: ULTRON timing: first text to PCM "
                            f"{first_pcm_ms:.0f} ms; "
                            f"PCM minus Live turn end {signed_end_ms:+.0f} ms (negative = PCM before turn end).")
                        labels = (("accumulation", "phrase_accumulation_ms"),
                                  ("segmentation", "segmentation_after_last_update_ms"),
                                  ("bridge queue", "bridge_queue_wait_ms"),
                                  ("voice startup", "tts_warmup_wait_ms"),
                                  ("worker queue", "worker_queue_wait_ms"),
                                  ("model lock", "model_lock_wait_ms"),
                                  ("Kokoro", "kokoro_inference_ms"),
                                  ("DSP", "ultron_dsp_ms"),
                                  ("PCM preparation", "pcm_preparation_ms"))
                        fields = [f"{label} {durations[key]:.1f} ms" for label, key in labels
                                  if durations[key] is not None]
                        if fields:
                            self.log(f"SYS: ULTRON stages [{metrics['trace'].id}]: "+"; ".join(fields)+".")
                    self._finish_playback()
                    continue
                async def speak():
                    if isinstance(text, str):
                        await self._synthesize(epoch, text, metrics, segment)
                    else:
                        try:
                            async for line in text:
                                await self._synthesize(epoch, _speakable(line), metrics, segment)
                        finally:
                            await text.aclose()

                self.speech = asyncio.create_task(speak())
                try:
                    await self.speech
                except asyncio.CancelledError:
                    if self.closed or asyncio.current_task().cancelling():
                        raise
                    # Only the child was cancelled by an interruption.
                except Exception as exc:
                    label = getattr(self.tts, "label", "Kokoro / ULTRON")
                    self.log(f"SYS: {label} speech failed: {exc}. Native Gemini audio remains muted.")
                finally:
                    self.speech = None
        except asyncio.CancelledError:
            raise

    async def close(self):
        self.closed = True
        self._cancel_timer()
        interrupt_voice = getattr(self.tts, "interrupt", None)
        if interrupt_voice is not None:
            interrupt_voice()
        tasks = [t for t in (self.reader, self.speaker, self.speech, self._warmup_task)
                 if t is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
