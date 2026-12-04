import numpy as np
from pedalboard import (
    Pedalboard,
    PitchShift,
    LowShelfFilter,
    PeakFilter,
    HighShelfFilter,
    Compressor,
    Gain,
    Distortion,
    Reverb,
)

SAMPLE_RATE = 24000  # Kokoro's native output rate

def apply_ultron_processing(audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> np.ndarray:
    """Takes raw Kokoro TTS audio and returns it processed into the ULTRON voice."""

    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    audio = np.asarray(audio, dtype=np.float32)

    # MAIN VOICE — intelligible, controlled, deep
    main_chain = Pedalboard([
        PitchShift(semitones=-5),
        LowShelfFilter(cutoff_frequency_hz=90, gain_db=3),
        PeakFilter(cutoff_frequency_hz=180, gain_db=2, q=1.0),
        PeakFilter(cutoff_frequency_hz=350, gain_db=-3, q=1.0),
        PeakFilter(cutoff_frequency_hz=2500, gain_db=-2, q=1.0),
        HighShelfFilter(cutoff_frequency_hz=8000, gain_db=-4),
        Compressor(threshold_db=-18, ratio=4.0, attack_ms=5.0, release_ms=120.0),
        Gain(gain_db=3),
        Reverb(room_size=0.25, wet_level=0.10, dry_level=0.90, damping=0.5),
    ])
    processed = main_chain(audio, samplerate)

    # GROWL LAYER — a full octave lower, muffled into pure texture, not words.
    # This is what actually reads as "evil" — sits underneath, adds menace and weight.
    growl_chain = Pedalboard([
        PitchShift(semitones=-12),
        LowShelfFilter(cutoff_frequency_hz=100, gain_db=4),
        HighShelfFilter(cutoff_frequency_hz=1500, gain_db=-8),  # dulls it so it's felt, not heard as speech
        Distortion(drive_db=12),
    ])
    growl = growl_chain(audio, samplerate)

    GROWL_MIX = 0.18
    combined = (processed * (1 - GROWL_MIX)) + (growl * GROWL_MIX)

    # Saturation, blended subtly on top of the combined signal
    saturated = Pedalboard([Distortion(drive_db=8)])(combined, samplerate)
    SATURATION_MIX = 0.11
    final = (combined * (1 - SATURATION_MIX)) + (saturated * SATURATION_MIX)

    # Safety: prevent clipping from stacked gain stages
    peak = np.max(np.abs(final))
    if peak > 0.98:
        final = final / peak * 0.98

    return final