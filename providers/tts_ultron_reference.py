"""Microsoft neural speech preset used by the linked ULTRON voice preview."""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from core.deep_vocal import warp_samples
from core.speech_trace import TracedPCM
from core.voice_profiles import CHRISTOPHER_PROFILES
from . import audio
from .base import DEFAULT_CAPS

_ENGLISH_VOICE = "en-US-ChristopherNeural"
_HINDI_VOICE = "hi-IN-MadhurNeural"
_RATE = "+15%"
_GREETING_CLIPS = {
    f"Good {period}, sir.{intro}": f"{period}{suffix}.mp3"
    for period in ("morning", "afternoon", "evening")
    for intro, suffix in (("", ""), (" I'll fetch the latest news for you.", "-news"))
}
_STREAM_START_BYTES = 9_600  # 1.6 seconds at the provider's 48 kbps MP3 rate
_DECODER_GUARD = audio.SPEAKER_RATE * 2 // 20  # Retain 50 ms at the incomplete MP3 boundary.
_GAIN_BLEND = audio.SPEAKER_RATE * 2 // 50


def _voice_for(text: str) -> tuple[str, str]:
    letters = [c for c in text if c.isalpha()]
    hindi = sum("\u0900" <= c <= "\u097F" for c in letters)
    if hindi > len(letters) / 2:
        return _HINDI_VOICE, "-15Hz"
    return _ENGLISH_VOICE, "-18Hz"


def _decode_and_warp(mp3: bytes) -> tuple[bytes, bytes]:
    import miniaudio

    try:
        decoded = miniaudio.decode(mp3, output_format=miniaudio.SampleFormat.FLOAT32,
                                   nchannels=1, sample_rate=audio.SPEAKER_RATE)
    except miniaudio.DecodeError as exc:
        raise RuntimeError("Could not decode Microsoft speech audio") from exc
    samples = np.asarray(decoded.samples, dtype=np.float32)
    if not samples.size:
        raise RuntimeError("Microsoft speech returned empty audio")
    modified = warp_samples(samples, decoded.sample_rate, quiet_pauses=True)
    fade = min(decoded.sample_rate // 200, len(modified) // 2)
    if fade:
        ramp = np.linspace(0, 1, fade, dtype=np.float32)
        modified[:fade] *= ramp
        modified[-fade:] *= ramp[::-1]
    return audio.to_pcm16(modified), audio.to_pcm16(samples)


class _SpeechBuffer:
    def __init__(self):
        self.mp3 = bytearray()
        self.next_render = _STREAM_START_BYTES
        self.played = 0
        self.overlap = b""

    async def render(self, *, final: bool) -> TracedPCM:
        try:
            pcm, dry = await asyncio.to_thread(_decode_and_warp, bytes(self.mp3))
        except RuntimeError:
            if final:
                raise
            return TracedPCM(b"")  # Revisit an incomplete MP3 on the next pass.
        end = len(pcm) if final else len(pcm) - _DECODER_GUARD
        start = self.played
        if end <= start:
            return TracedPCM(b"")
        # The same samples are decoded each pass. Blend the change in the
        # utterance's peak gain over the retained, unplayed samples.
        wet = pcm[start:end]
        count = min(len(wet), len(self.overlap)) // 2
        if count:
            keep = np.linspace(1, 0, count, dtype=np.float32)
            old = np.frombuffer(self.overlap, dtype="<i2", count=count)
            new = np.frombuffer(wet, dtype="<i2", count=count)
            wet = (old * keep + new * (1 - keep)).astype("<i2").tobytes() + wet[count * 2:]
        self.played = end
        self.overlap = pcm[end:end + _GAIN_BLEND]
        return TracedPCM(wet, articulation=dry[start:end])


class UltronReferenceTTS:
    voice = _ENGLISH_VOICE
    label = "Deep-Vocal (Christopher)"
    caps = dict(DEFAULT_CAPS, audio_out=True)
    speak_continuously = True
    supports_trace = True

    def __init__(self, cfg=None):
        self.profile_id = (cfg or {}).get("profile", "deep_vocal")
        self.profile = CHRISTOPHER_PROFILES[self.profile_id]
        self.label = self.profile.label
        missing = [name for name in ("edge_tts", "miniaudio") if find_spec(name) is None]
        if self.profile.playback_speed != 1.0 and find_spec("pedalboard") is None:
            missing.append("pedalboard")
        if missing:
            raise RuntimeError("Install speech dependencies from requirements.txt: " + ", ".join(missing))

    async def warmup(self, _log=None) -> None:
        def load():
            import_module("edge_tts")
            import_module("miniaudio")
            if self.profile.playback_speed != 1.0:
                import_module("pedalboard")

        await asyncio.to_thread(load)

    def has_local_clip(self, text: str) -> bool:
        return text in _GREETING_CLIPS

    async def speak(self, text: str, *, trace=None, segment_id=0):
        processor = None
        if self.profile.playback_speed != 1.0:
            from core.voice_profile_audio import ProfileAudio
            processor = ProfileAudio(self.profile, audio.SPEAKER_RATE)
        async with aclosing(self._speak_reference(text, trace=trace, segment_id=segment_id)) as stream:
            async for packet in stream:
                if processor is None:
                    yield packet
                else:
                    for rendered in await asyncio.to_thread(processor.process, packet):
                        for piece in audio.chunk(rendered, ms=40):
                            yield piece
        if processor is not None:
            for rendered in await asyncio.to_thread(processor.flush):
                for piece in audio.chunk(rendered, ms=40):
                    yield piece

    async def _speak_reference(self, text: str, *, trace=None, segment_id=0):
        if not text.strip():
            return
        if filename := _GREETING_CLIPS.get(text):
            clip = Path(__file__).with_name("voice_assets") / filename
            try:
                encoded = await asyncio.to_thread(clip.read_bytes)
                pcm, dry = await asyncio.to_thread(_decode_and_warp, encoded)
            except (OSError, RuntimeError):
                pass  # An incomplete installation can still synthesize the line.
            else:
                for piece in audio.chunk(TracedPCM(pcm, articulation=dry), ms=40):
                    yield piece
                return

        edge_tts = await asyncio.to_thread(import_module, "edge_tts")
        voice, pitch = _voice_for(text)
        speech = _SpeechBuffer()
        if trace is not None:
            trace.mark("microsoft_request_start", segment=segment_id)
        async with asyncio.timeout(12):
            async for event in edge_tts.Communicate(text, voice, rate=_RATE, pitch=pitch).stream():
                if event["type"] == "audio":
                    if not speech.mp3 and trace is not None:
                        trace.mark("microsoft_first_audio", segment=segment_id)
                    speech.mp3.extend(event["data"])
                    if len(speech.mp3) >= speech.next_render:
                        speech.next_render = len(speech.mp3) + max(3_600, len(speech.mp3) // 4)
                        packet = await speech.render(final=False)
                        if packet and trace is not None:
                            trace.mark_once("microsoft_pcm_ready", identity=segment_id, segment=segment_id)
                        for piece in audio.chunk(packet, ms=40):
                            yield piece
        if not speech.mp3:
            raise RuntimeError("Microsoft speech returned no audio")
        if trace is not None:
            trace.mark("microsoft_stream_end", segment=segment_id)
        packet = await speech.render(final=True)
        if trace is not None:
            trace.mark_once("microsoft_pcm_ready", identity=segment_id, segment=segment_id)
        for piece in audio.chunk(packet, ms=40):
            yield piece
