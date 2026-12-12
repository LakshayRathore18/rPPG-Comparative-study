
"""Power spectrum and peak eligibility used in the frozen selection score."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import detrend, find_peaks, periodogram
import config as cfg


def select_peak(frequency, power, edge_guard=0.):
    best = int(np.argmax(power))
    tied = int(np.isclose(power, power[best], rtol=cfg.PEAK_TIE_RTOL, atol=0).sum())
    local = [i for i in find_peaks(power)[0] if
             frequency[0] + edge_guard < frequency[i] < frequency[-1] - edge_guard]
    top = []
    for i in sorted(local, key=lambda i: (-power[i], i)):
        if all(abs(frequency[i] - frequency[j]) >= cfg.PEAK_SEPARATION_HZ - cfg.TOLERANCE for j in top):
            top.append(i)
        if len(top) == 3:
            break
    edge = frequency[best] <= frequency[0] + edge_guard or frequency[best] >= frequency[-1] - edge_guard
    reason = ("tied_dominant_bins" if tied > 1 else "band_edge" if edge else
              "no_interior_dominant_peak" if best not in local else "")
    harmonic = not reason and any(
        i != best and power[i] >= cfg.HARMONIC_POWER_FRACTION * power[best]
        and min(abs(frequency[i] - frequency[best] / 2), abs(frequency[i] - 2 * frequency[best]))
        <= max(cfg.PEAK_SEPARATION_HZ, edge_guard * 2, frequency[1] - frequency[0]) for i in local
    )
    return dict(predicted_bpm=None if reason else float(cfg.BPM_PER_HZ * frequency[best]),
                peak_hz=float(frequency[best]), peak_mass=float(power[best]), reason=reason,
                tied_bins=tied, top_bpm=[float(cfg.BPM_PER_HZ * frequency[i]) for i in top],
                harmonic_ambiguous=bool(harmonic))


@dataclass
class Spectrum:
    frequency: np.ndarray
    mass: np.ndarray
    common: np.ndarray
    spacing: float
    concentration: float
    peak: dict
    band_power: float
    density: np.ndarray


def group_spectrum(values, fps):
    if not np.isfinite(values).all():
        return "nonfinite_samples", None
    if len(values) < cfg.MIN_SPECTRAL_SAMPLES:
        return "insufficient_samples", None
    signal = detrend(values, type="linear")
    if not np.isfinite(signal).all():
        return "nonfinite_detrended_signal", None
    if np.std(signal) <= cfg.STD_FLOOR:
        return "constant_or_degenerate", None
    frequency, power = periodogram(signal, fs=fps, window="hann", detrend=False, scaling="density",
                                   nfft=len(values), return_onesided=True)
    if not np.isfinite(power).all():
        return "nonfinite_spectrum", None
    spacing = fps / len(values)
    band = (frequency >= cfg.BAND_HZ[0]) & (frequency <= cfg.BAND_HZ[1])
    freq, band_power = frequency[band], power[band]
    total = float(band_power.sum() * spacing)
    if len(freq) < cfg.MIN_BAND_BINS:
        return "insufficient_band_bins", None
    if total <= max(cfg.BAND_POWER_FLOOR, cfg.BAND_FRACTION_FLOOR * float(power.sum() * spacing)):
        return "near_zero_band_power", None
    mass = band_power / band_power.sum()
    peak = select_peak(freq, mass)
    concentration = (float(np.clip(mass[np.abs(freq - peak["peak_hz"]) <=
                                        cfg.PEAK_RADIUS_HZ + cfg.TOLERANCE].sum(), 0, 1))
                     if not peak["reason"] else 0.)
    common = np.interp(cfg.GRID, freq, mass, left=0, right=0)
    common /= common.sum()
    return "valid_psd", Spectrum(freq, mass, common, spacing, concentration, peak, total, band_power)
