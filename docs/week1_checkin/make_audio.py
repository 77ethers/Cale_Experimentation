"""Synthesize an original, cozy lo-fi Rhodes & marimba soundtrack + subtle synced micro-SFX
for docs/week1_checkin/cale_week1_explainer.mp4 (72.0s, 44.1 kHz stereo WAV).
"""

from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

SR = 44100
DURATION = 90.0
N_SAMPLES = int(SR * DURATION)
BPM = 96.0
BEAT = 60.0 / BPM  # 0.625 s


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def add_stereo(buf: np.ndarray, t0: float, mono: np.ndarray, pan: float = 0.0, gain: float = 1.0):
    """Mix a mono sound into stereo buffer buf (shape [N, 2]) at time t0 with pan in [-1, 1]."""
    i0 = int(round(t0 * SR))
    if i0 >= N_SAMPLES or i0 + len(mono) <= 0:
        return
    src_start = max(0, -i0)
    dst_start = max(0, i0)
    length = min(len(mono) - src_start, N_SAMPLES - dst_start)
    if length <= 0:
        return
    seg = mono[src_start : src_start + length] * gain
    # Constant-power pan
    ang = (pan + 1.0) * 0.25 * np.pi
    buf[dst_start : dst_start + length, 0] += seg * np.cos(ang)
    buf[dst_start : dst_start + length, 1] += seg * np.sin(ang)


def synth_rhodes_note(hz: float, dur: float) -> np.ndarray:
    """Warm Rhodes-like electric piano note: pillowy fundamental + gentle bell tine."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    # Smooth attack + gentle decay + release
    att = np.minimum(1.0, t / 0.018)
    dec = np.exp(-t * 0.72)
    rel = np.minimum(1.0, np.maximum(0.0, (dur - t) / 0.14))
    env = att * dec * rel

    # Soft tine transient (3rd & 4th harmonic)
    tine_env = np.exp(-t * 14.0) * att
    trem = 1.0 + 0.035 * np.sin(2.0 * np.pi * 3.8 * t)

    sig = (
        1.00 * np.sin(2.0 * np.pi * hz * t)
        + 0.24 * np.sin(2.0 * np.pi * 2.0 * hz * t) * np.exp(-t * 1.4)
        + 0.08 * np.sin(2.0 * np.pi * 3.0 * hz * t) * tine_env
        + 0.04 * np.sin(2.0 * np.pi * 4.0 * hz * t) * tine_env
    )
    return sig * env * trem


def synth_marimba(hz: float, dur: float = 0.55) -> np.ndarray:
    """Warm wooden marimba pluck."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    att = np.minimum(1.0, t / 0.005)
    env = att * np.exp(-t * 7.2)
    # Marimba overtone near 4x fundamental, decays very fast
    ov = 0.18 * np.sin(2.0 * np.pi * 3.98 * hz * t) * np.exp(-t * 32.0)
    sig = np.sin(2.0 * np.pi * hz * t) + 0.12 * np.sin(2.0 * np.pi * 2.0 * hz * t) * np.exp(-t * 16.0) + ov
    return sig * env


def synth_bass(hz: float, dur: float) -> np.ndarray:
    """Round cozy sub-bass note."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    att = np.minimum(1.0, t / 0.025)
    rel = np.minimum(1.0, np.maximum(0.0, (dur - t) / 0.12))
    env = att * np.exp(-t * 0.9) * rel
    sig = 0.88 * np.sin(2.0 * np.pi * hz * t) + 0.22 * np.sin(2.0 * np.pi * 2.0 * hz * t)
    return sig * env


def synth_soft_kick() -> np.ndarray:
    dur = 0.16
    t = np.arange(int(SR * dur)) / SR
    freq = 48.0 + 68.0 * np.exp(-t * 38.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    env = np.minimum(1.0, t / 0.004) * np.exp(-t * 24.0)
    return np.sin(phase) * env


def synth_shaker(rng: np.random.Generator, accent: float = 1.0) -> np.ndarray:
    dur = 0.065
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    b, a = butter(2, [3800 / (SR / 2), 8200 / (SR / 2)], btype="band")
    filt = filtfilt(b, a, noise)
    env = np.minimum(1.0, t / 0.006) * np.exp(-t * 58.0)
    return filt * env * accent


def synth_snip(rng: np.random.Generator) -> np.ndarray:
    """Crisp soft scissor snip SFX."""
    dur = 0.14
    n = int(SR * dur)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    b, a = butter(2, [2400 / (SR / 2), 6800 / (SR / 2)], btype="band")
    clic = filtfilt(b, a, noise) * np.exp(-t * 48.0)
    metallic = np.sin(2.0 * np.pi * (1900 + 600 * np.exp(-t * 40)) * t) * np.exp(-t * 38.0)
    return 0.55 * clic + 0.35 * metallic


def synth_poof_chime(rng: np.random.Generator) -> np.ndarray:
    """Playful comic POOF + tiny sparkle chime for Rival cancellation!"""
    dur = 0.65
    n = int(SR * dur)
    t = np.arange(n) / SR
    # Soft airy pop
    pop_f = 220.0 * np.exp(-t * 14.0) + 70.0
    pop = np.sin(2.0 * np.pi * np.cumsum(pop_f) / SR) * np.exp(-t * 20.0)
    puff = rng.standard_normal(n)
    b, a = butter(2, 1600 / (SR / 2), btype="low")
    puff = filtfilt(b, a, puff) * np.exp(-t * 18.0) * 0.4
    # Bright little 2-note chime (C6 -> F6)
    ch1 = synth_marimba(midi_to_hz(84), 0.45)
    ch2 = synth_marimba(midi_to_hz(89), 0.50)
    out = 0.55 * pop + puff
    out[: len(ch1)] += 0.38 * ch1
    off = int(0.08 * SR)
    out[off : off + len(ch2)] += 0.42 * ch2[: max(0, n - off)]
    return out


def add_warm_reverb(stereo: np.ndarray) -> np.ndarray:
    """Subtle cozy room ambience using clean multi-tap stereo delays."""
    out = stereo.copy()
    taps = [
        (0.037, 0.14, 0.08),
        (0.071, 0.07, 0.13),
        (0.118, 0.09, 0.06),
        (0.173, 0.05, 0.08),
    ]
    for delay_s, gl, gr in taps:
        d = int(delay_s * SR)
        out[d:, 0] += stereo[:-d, 1] * gl
        out[d:, 1] += stereo[:-d, 0] * gr
    return out


def generate_soundtrack(out_wav: Path) -> dict:
    rng = np.random.default_rng(42)
    mix = np.zeros((N_SAMPLES, 2), dtype=np.float64)

    # Cozy 4-bar chord progression in F major: Fmaj7 -> Dm7 -> Bbmaj7 -> C9
    # MIDI notes: [bass, chord voicings...]
    prog = [
        (41, [53, 57, 60, 64]),  # Fmaj7
        (38, [50, 57, 60, 64]),  # Dm9/7
        (34, [46, 53, 57, 62]),  # Bbmaj7
        (36, [48, 55, 58, 62]),  # C9
    ]

    # Friendly pentatonic marimba motif (8th-note offsets inside a 4-beat bar, MIDI note)
    melodies = [
        [(0.0, 69), (1.5, 72), (2.5, 74), (3.5, 72)],  # bar 0 (Fmaj7)
        [(0.0, 69), (1.0, 67), (2.0, 65), (3.0, 69)],  # bar 1 (Dm7)
        [(0.0, 74), (1.5, 72), (2.5, 69), (3.5, 67)],  # bar 2 (Bbmaj7)
        [(0.0, 67), (1.0, 69), (2.0, 72), (3.0, 74)],  # bar 3 (C9)
    ]

    bar_len = 4.0 * BEAT  # 2.5 s
    n_bars = int(DURATION / bar_len) + 1
    kick = synth_soft_kick()

    for bar in range(n_bars):
        t_bar = bar * bar_len
        if t_bar >= DURATION - 1.5:
            break
        bass_m, chord_ms = prog[bar % 4]

        # Gentle energy contour across the 90s video
        energy = 0.85 if t_bar < 24.0 else (0.95 if t_bar < 69.0 else 1.05)

        # 1. Warm Rhodes chord (slightly strummed for human feel)
        for idx, m in enumerate(chord_ms):
            pan = -0.35 + 0.70 * (idx / max(1, len(chord_ms) - 1))
            note = synth_rhodes_note(midi_to_hz(m), bar_len * 0.96)
            add_stereo(mix, t_bar + idx * 0.028, note, pan=pan, gain=0.115 * energy)

        # 2. Cozy Bass on beats 1 and 3.5 (gentle bounce)
        add_stereo(mix, t_bar, synth_bass(midi_to_hz(bass_m), 2.3 * BEAT), pan=-0.05, gain=0.17 * energy)
        add_stereo(mix, t_bar + 2.5 * BEAT, synth_bass(midi_to_hz(bass_m), 1.4 * BEAT), pan=0.05, gain=0.13 * energy)

        # 3. Playful Marimba melody (with dotted-eighth echo)
        for beat_off, m in melodies[bar % 4]:
            t_note = t_bar + beat_off * BEAT
            if t_note >= DURATION - 2.2:
                continue
            # Slight octave sparkle in finale (t >= 70s)
            m_use = m + (12 if (t_bar >= 70.0 and beat_off >= 2.0) else 0)
            plk = synth_marimba(midi_to_hz(m_use), 0.55)
            pan = -0.25 if (bar % 2 == 0) else 0.25
            add_stereo(mix, t_note, plk, pan=pan, gain=0.125 * energy)
            # Soft echo tap
            add_stereo(mix, t_note + 0.75 * BEAT, plk, pan=-pan, gain=0.042 * energy)

        # 4. Soft lo-fi groove (starts subtly after bar 1, fades cleanly before finale)
        if 1 <= bar and t_bar < DURATION - 3.5:
            add_stereo(mix, t_bar, kick, pan=0.0, gain=0.13)
            add_stereo(mix, t_bar + 2.5 * BEAT, kick, pan=0.0, gain=0.09)
            for eighth in range(8):
                acc = 0.032 if eighth % 2 == 0 else 0.018
                sh = synth_shaker(rng, accent=acc)
                add_stereo(mix, t_bar + eighth * 0.5 * BEAT, sh, pan=0.22 if eighth % 2 else -0.22, gain=1.0)

    # Final resolving cozy Fmaj9 chord at t = 87.3s
    for idx, m in enumerate([53, 57, 60, 64, 67, 72]):
        pan = -0.4 + 0.8 * (idx / 5.0)
        add_stereo(mix, 87.3 + idx * 0.045, synth_rhodes_note(midi_to_hz(m), 2.65), pan=pan, gain=0.105)

    # 5. Subtle Synced Micro-SFX (low volume, musical)
    # Soft wooden scene transition taps
    for st in [7.5, 16.5, 25.0, 34.0, 49.0, 59.5, 70.0, 80.5]:
        add_stereo(mix, st, synth_marimba(midi_to_hz(77), 0.28), pan=0.0, gain=0.10)

    # Crisp scissor snip when Taxi is cut (t = 20.0s)
    add_stereo(mix, 19.98, synth_snip(rng), pan=0.0, gain=0.24)

    # Playful POOF + chime when Ambulance cancels -Taxi (t = 45.8s)
    add_stereo(mix, 45.78, synth_poof_chime(rng), pan=0.0, gain=0.26)

    # Rising sparkle triad when Zero-Training Ceiling hits 77-80% (t = 74.3s)
    for i, m in enumerate([72, 77, 81]):
        add_stereo(mix, 74.3 + i * 0.09, synth_marimba(midi_to_hz(m), 0.45), pan=-0.2 + 0.2 * i, gain=0.12)

    # Subtle room sheen + gentle warmth lowpass (removes any harsh digital highs)
    mix = add_warm_reverb(mix)
    b_lp, a_lp = butter(2, 9200 / (SR / 2), btype="low")
    mix[:, 0] = filtfilt(b_lp, a_lp, mix[:, 0])
    mix[:, 1] = filtfilt(b_lp, a_lp, mix[:, 1])

    # Smooth fade-in (0.8s) and fade-out (2.2s)
    fi = int(0.8 * SR)
    fo = int(2.2 * SR)
    mix[:fi] *= np.linspace(0.0, 1.0, fi)[:, None] ** 1.5
    mix[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None] ** 1.8

    # Gentle soft saturation + target cozy background loudness (-16.5 dBFS RMS, peak <= -2 dBFS)
    mix = np.tanh(mix * 1.15)
    rms = float(np.sqrt(np.mean(mix ** 2)))
    target_rms = 10 ** (-16.5 / 20.0)
    mix *= target_rms / max(rms, 1e-9)
    peak = float(np.max(np.abs(mix)))
    if peak > 0.78:
        mix *= 0.78 / peak

    pcm = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(out_wav), SR, pcm)

    final_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean((pcm / 32767.0) ** 2))) + 1e-12)
    final_peak_db = 20.0 * np.log10(float(np.max(np.abs(pcm / 32767.0))) + 1e-12)
    return {"path": str(out_wav), "duration": DURATION, "rms_db": round(final_rms_db, 2), "peak_db": round(final_peak_db, 2)}


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "soundtrack.wav"
    info = generate_soundtrack(out)
    print(f"Generated {info['path']} ({info['duration']:.1f}s, RMS={info['rms_db']} dBFS, peak={info['peak_db']} dBFS)")
