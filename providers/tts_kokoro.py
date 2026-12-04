"""Installed Kokoro -> optional ULTRON DSP -> the app's existing PCM queue.

No playback or GUI here. The normal main.py speaker path receives processed
24 kHz int16 mono, so its device selection and audio-driven visemes also use it.
Kokoro and DSP run on a worker. A cancelled worker owns its own DSP state and
cannot leak delayed samples into a subsequent response.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib.util import find_spec
import logging
import json
import queue
import threading
import time

from . import audio
from .base import DEFAULT_CAPS, Field

log = logging.getLogger(__name__)


class KokoroTTS:
    supports_trace = True
    def __init__(self, cfg=None):
        from core.ultron_voice import load_config

        self.settings = load_config()
        self.enabled = str((cfg or {}).get("enabled", "1")).strip().lower() not in ("", "0", "false", "no", "off")
        self.voice = self.settings["kokoro_voice"]
        self.speed = self.settings["speed"]
        self.caps = dict(DEFAULT_CAPS, audio_out=True)
        self._pipeline = None
        self._model_lock = threading.Lock()
        self._stops_lock = threading.Lock()
        self._stops = set()
        # Keep inference and warmup on the SAME worker, so thread-local model
        # caches warmed at startup are available to actual speech as well.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kokoro-ultron")
        self._warmed = False
        self._inference_context = nullcontext
        self._notifications = {}
        self._cache = OrderedDict()
        from core.speech_text import Pronunciations
        try:
            self.pronunciations = Pronunciations()
        except (OSError, ValueError) as exc:
            log.warning("Pronunciation dictionary ignored: %s", exc)
            self.pronunciations = None

    def _init(self):
        """Called under the model lock on a worker; never installs an engine."""
        if self._pipeline is None:
            import os
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            import torch
            from kokoro import KPipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                torch.set_num_threads(max(1, min(self.settings["latency"]["cpu_threads"], os.cpu_count() or 4)))
            self._inference_context = torch.inference_mode
            self._pipeline = KPipeline(lang_code=self.voice[0].lower(),
                                       repo_id="hexgrad/Kokoro-82M", device=device)

    def _generate(self, text):
        with self._inference_context():
            spoken = self.pronunciations.apply(text) if self.pronunciations is not None else text
            yield from self._pipeline(spoken, voice=self.voice, speed=self.speed)

    @property
    def warmed(self):
        return self._warmed

    async def warmup(self, log=None):
        def warm():
            with self._model_lock:
                if self._warmed:
                    return
                self._init()
                for _ in self._generate("Ready."):
                    pass
                self._warmed = True
        await asyncio.get_running_loop().run_in_executor(self._executor, warm)

    def interrupt(self):
        # Do not mutate DSP while its worker is executing a filter. Each worker
        # checks its event before/after every 50 ms slice and resets in finally.
        with self._stops_lock:
            for stop in self._stops:
                stop.set()
                notify = self._notifications.get(stop)
                if notify:
                    notify()

    async def speak(self, text, *, trace=None, segment_id=0):
        if not self.enabled or not text.strip():
            return
        stop = threading.Event()
        loop = asyncio.get_running_loop()
        ready = asyncio.Event()
        def notify():
            try:
                loop.call_soon_threadsafe(ready.set)
            except RuntimeError:
                pass  # The owning session has already closed its event loop.
        with self._stops_lock:
            self._stops.add(stop)
            self._notifications[stop] = notify
        chunks = queue.Queue(maxsize=4)

        def mark(stage, **values):
            if trace is not None:
                trace.mark(stage, segment=segment_id, **values)

        def put(value):
            while not stop.is_set():
                try:
                    queued_at = time.perf_counter()
                    chunks.put(value, timeout=0.05)
                    if isinstance(value, bytes) and value and trace is not None:
                        trace.mark_once("pcm_enqueue", identity=segment_id, at=queued_at, segment=segment_id)
                    notify()
                    return True
                except queue.Full:
                    pass
            return False

        def synthesize():
            mark("tts_worker_start", model_warmed=self._warmed, voice=self.voice, speed=self.speed)
            dsp = None
            try:
                from core.ultron_voice import UltronVoice
                from core.tts import _to_numpy

                try:
                    dsp = UltronVoice(audio.SPEAKER_RATE, self.settings)
                except Exception:
                    log.exception("ULTRON initialization failed; using dry Kokoro")
                # A previous inference cannot be force-killed inside PyTorch.
                # Wait without holding up the event loop, and stop if cancelled.
                mark("model_lock_wait_start")
                while not stop.is_set():
                    if self._model_lock.acquire(timeout=0.05):
                        break
                else:
                    return
                try:
                    mark("model_lock_acquired")
                    if stop.is_set():
                        return
                    self._init()
                    speech = self.settings["speech"]
                    cache_key = (text, self.voice, self.speed, json.dumps(self.settings, sort_keys=True),
                                 repr(self.pronunciations.overrides) if self.pronunciations else "")
                    if cache_key in self._cache:
                        mark("synthesis_cache_hit")
                        pcm = self._cache.pop(cache_key)
                        self._cache[cache_key] = pcm
                        for piece in audio.chunk(pcm):
                            if not put(piece):
                                return
                        return
                    cached = []
                    iterator = iter(self._generate(text))
                    while not stop.is_set():
                        mark("kokoro_synthesis_start")
                        try:
                            _, _, samples = next(iterator)
                        except StopIteration:
                            mark("kokoro_synthesis_end", has_audio=False)
                            break
                        mark("kokoro_synthesis_end", has_audio=samples is not None)
                        mark("kokoro_segment_ready")
                        if stop.is_set():
                            return
                        if samples is None:
                            continue
                        arr = _to_numpy(samples).reshape(-1)
                        if dsp is not None:
                            try:
                                mark("dsp_start")
                                arr = dsp.process_segment(arr)
                                mark("dsp_end")
                            except Exception:
                                log.exception("Recovered ULTRON processing failed; using dry Kokoro")
                                dsp.reset()
                                dsp = None
                        if stop.is_set():
                            return
                        # Only segment-edge padding is removed AFTER the voice
                        # effects. Internal pauses and DSP parameters stay intact.
                        if self.settings["enabled"] and speech["trim_boundary_silence"]:
                            from core.speech_audio import trim_boundary_silence
                            arr, trimmed = trim_boundary_silence(arr, audio.SPEAKER_RATE,
                                **{k: speech[k] for k in ("threshold_db", "lead_ms", "tail_ms", "fade_ms")})
                            mark("boundary_padding_trimmed", **trimmed)
                        # Bound work and cancellation granularity, including a
                        # long Kokoro sentence. Preserve its native pauses.
                        for start in range(0, len(arr), 1200):
                            if stop.is_set():
                                return
                            piece = arr[start:start+1200]
                            pcm = audio.to_pcm16(piece)
                            cached.append(pcm)
                            if pcm and not put(pcm):
                                return
                    if dsp is not None and not stop.is_set():
                        for pcm in audio.chunk(audio.to_pcm16(dsp.flush())):
                            if not put(pcm):
                                return
                    if not stop.is_set() and speech["cache_entries"] and len(text) <= speech["cache_max_chars"]:
                        self._cache[cache_key] = b"".join(cached)
                        while len(self._cache) > speech["cache_entries"]:
                            self._cache.popitem(last=False)
                finally:
                    self._model_lock.release()
            except Exception as exc:
                put(exc)
            finally:
                if dsp is not None:
                    dsp.reset()
                put(None)

        mark("tts_worker_submit")
        self._executor.submit(synthesize)
        try:
            while not stop.is_set():
                ready.clear()
                try:
                    item = chunks.get_nowait()
                except queue.Empty:
                    await ready.wait()
                    continue
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop.set()
            with self._stops_lock:
                self._stops.discard(stop)
                self._notifications.pop(stop, None)
            # Worker checks the stop event even when its bounded queue is full.
            # Do not join a non-cancellable PyTorch inference on the event loop.


def available():
    return find_spec("kokoro") is not None


PROVIDER = {
    "id": "kokoro", "kind": "tts", "label": "Kokoro / ULTRON",
    "hint": "Installed Kokoro voice; settings in config/ultron_voice.json",
    "requires": ("kokoro",),
    "needs": (Field("enabled", "Speak responses", kind="bool", default="1", required=False),),
    "caps": {"audio_out": True}, "factory": KokoroTTS,
}
