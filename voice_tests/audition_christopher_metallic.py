"""Matched Christopher speed/DSP auditions using the real provider, offline.

Run: python -m voice_tests.audition_christopher_metallic
Historical WAVs/settings are left intact; all variants use the same local clip.
"""
import asyncio
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch
import wave

import numpy as np

from core.voice_profiles import CHRISTOPHER_PROFILES, ChristopherProfile, CinematicDSP
from providers import audio
from providers.tts_ultron_reference import UltronReferenceTTS, _decode_and_warp

OUTPUT = Path(__file__).resolve().parent / "christopher_ultron_065_audition"
HISTORICAL = OUTPUT.with_name("christopher_metallic_audition")
TEXT = "Good morning, sir. I'll fetch the latest news for you."
BASELINE = ChristopherProfile("Deep-Vocal Christopher (Metallic 0.5x)", 0.5, CinematicDSP())
VARIANTS = (
    ("current_05x", "01_christopher_current_05x.wav", BASELINE),
    ("speed_only_065x", "02_christopher_speed_only_065x.wav",
     replace(BASELINE, label="Christopher 0.65x (historical DSP)", playback_speed=0.65)),
    ("ultron_065x", "03_christopher_ultron_065x.wav", CHRISTOPHER_PROFILES["deep_vocal_metallic"]),
)


def band_energy(samples, rate):
    """Windowed power ratios; tonal balance evidence, not intelligibility scores."""
    size = 4096
    padded = np.pad(samples, (0, max(0, size - len(samples))))
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)[::size // 2]
    power = np.mean(np.abs(np.fft.rfft(windows * np.hanning(size), axis=1)) ** 2, axis=0)
    hz = np.fft.rfftfreq(size, 1 / rate)
    total = max(float(np.sum(power)), 1e-30)
    return {name: float(100 * np.sum(power[(hz >= low) & (hz < high)]) / total)
            for name, low, high in (("sub_40_90_hz", 40, 90), ("bass_40_180_hz", 40, 180),
                                    ("low_mid_180_500_hz", 180, 500), ("presence_1_5_khz", 1000, 5000))}


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, audio.SPEAKER_RATE)
        return wav.readframes(wav.getnframes())


async def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    asset = OUTPUT.parents[1] / "providers/voice_assets/morning-news.mp3"
    encoded = asset.read_bytes()
    reference, _ = _decode_and_warp(encoded)
    report = {"text": TEXT, "source": "bundled Microsoft Christopher Neural morning-news.mp3",
              "source_sha256": hashlib.sha256(encoded).hexdigest(),
              "network_used": False, "settings_changed": False, "sample_rate": audio.SPEAKER_RATE,
              "limitations": ["No human listening or live microphone/session test performed.",
                              "Band energy measures tonal balance, not perceived intelligibility or character.",
                              "One bundled greeting; extended pronunciation needs listening review."]}
    # Make an accidental cache miss fail instead of using the network.
    with patch("edge_tts.Communicate", side_effect=AssertionError("Auditions must stay offline")):
        original = b"".join([p async for p in UltronReferenceTTS().speak(TEXT)])
        assert original == reference, "Original Christopher output changed"
        archived_original = HISTORICAL / "christopher_original.wav"
        if archived_original.exists():
            assert original == read_pcm(archived_original), "Archived original changed"
        report["original_unchanged"] = {"pcm_sha256": hashlib.sha256(original).hexdigest(),
                                        "matches_decode_and_warp": True,
                                        "matches_archived_wav": archived_original.exists()}
        for key, filename, profile in VARIANTS:
            provider = UltronReferenceTTS({"profile": "deep_vocal_metallic"})
            # Audition-only profile override; no registry or saved setting mutation.
            provider.profile = profile
            started = time.perf_counter()
            packets = [p async for p in provider.speak(TEXT)]
            pcm = b"".join(packets)
            elapsed = time.perf_counter() - started
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768
            assert len(pcm) and np.isfinite(samples).all()
            assert len(samples) == round(len(reference) / 2 / profile.playback_speed), "Stretch duration changed"
            assert max(np.abs(samples)) <= 10 ** (profile.dsp.ceiling_db / 20)
            assert all(bytes(p) == p.articulation and len(p) <= 1920 for p in packets)
            archived_baseline = HISTORICAL / "christopher_metallic_05x.wav"
            if key == "current_05x" and archived_baseline.exists():
                assert pcm == read_pcm(archived_baseline), "Historical metallic baseline changed"
                report["baseline_matches_archived_wav"] = True
            with wave.open(str(OUTPUT / filename), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(audio.SPEAKER_RATE)
                wav.writeframes(pcm)
            report[key] = {
                "filename": filename, "profile": asdict(profile),
                "duration_seconds": len(samples) / audio.SPEAKER_RATE,
                "words_per_minute": len(TEXT.split()) * 60 / (len(samples) / audio.SPEAKER_RATE),
                "peak_dbfs": float(20 * np.log10(max(np.max(np.abs(samples)), 1e-12))),
                "rms_dbfs": float(20 * np.log10(max(np.sqrt(np.mean(samples ** 2)), 1e-12))),
                "clipped_samples": int(np.count_nonzero(np.abs(samples) >= 32767 / 32768)),
                "band_energy_percent": band_energy(samples, audio.SPEAKER_RATE),
                "render_seconds": elapsed, "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
            }
            print(f"{filename}: {report[key]['duration_seconds']:.3f}s, "
                  f"peak {report[key]['peak_dbfs']:.2f} dBFS, "
                  f"bass {report[key]['band_energy_percent']['bass_40_180_hz']:.1f}%")
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Auditions and measurements: {OUTPUT}")


if __name__ == "__main__":
    asyncio.run(main())
