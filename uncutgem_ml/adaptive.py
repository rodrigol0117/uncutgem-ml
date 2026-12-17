"""Smart sweeping (STRETCH GOAL, SIMULATION ONLY).

Today the device spends equal time on all 128 frequencies, but only the points
on the slopes of the resonance bumps tell you where the bumps are. Smart
sweeping spends a first slice of the time budget on a normal sweep, asks
GemReader where the resonances probably are, then spends the rest of the
budget re-measuring the most informative frequencies.

Real use would need a firmware change: the published firmware steps through a
pre-computed sweep table, and would need a serial command to measure chosen
frequencies instead. That is out of scope here. This module only shows, in
simulation, how much time it could save.
"""
import numpy as np

from .sim import N_POINTS


def allocate(clean_spectrum, n_reads, floor=0.05):
    """Split `n_reads` point-readings across 128 frequencies, in proportion to
    how informative each point is about the resonance positions.

    For a bump at an unknown position, the information a point carries scales
    with the square of the bump's slope there (Fisher information), so readings
    go to the slopes, with a small floor everywhere so nothing is ignored."""
    s = np.asarray(clean_spectrum, float)
    slope = np.gradient(s) ** 2
    slope = np.convolve(slope, np.ones(3) / 3, mode="same")
    w = slope / (slope.sum() + 1e-12) + floor / N_POINTS
    w = w / w.sum()
    counts = np.floor(w * n_reads).astype(int)
    # hand out the rounding remainder to the largest weights
    rem = int(n_reads - counts.sum())
    if rem > 0:
        counts[np.argsort(-w)[:rem]] += 1
    return counts


def plan_two_stage(reader, first_on, first_off, first_reads_per_point, total_reads, calibration=None):
    """Given a first uniform pass, return the readings per point for the second pass."""
    r = reader.read(first_on, first_off, calibration=calibration)
    remaining = total_reads - first_reads_per_point * N_POINTS
    return allocate(r.clean_spectrum, max(remaining, 0)), r
