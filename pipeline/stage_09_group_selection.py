
"""Rank video-only candidates using the frozen score and tie order."""
import numpy as np

from pipeline.stage_08_filtering import prepare_candidate, select_candidate


def pulse_fields(group, fields, fps):
    return prepare_candidate(group, *(fields[key] for key in ("filtered", "count", "status", "edge")), fps)


def selection(fields, fps, time):
    candidates = [pulse_fields(group, item, fps) for group, item in enumerate(fields)]
    eligible = [candidate for candidate in candidates if candidate.eligible]
    chosen = select_candidate(eligible) if eligible else None
    wave = chosen.normalized if chosen is not None else np.full(len(time), np.nan)
    arrays = dict(time_seconds=time, standardized=wave, valid=np.isfinite(wave),
                  selected_group=np.array(chosen.group if chosen is not None else -1, dtype=int),
                  selected_pos=chosen.raw if chosen is not None else np.full(len(time), np.nan),
                  candidate_standardized=np.stack([candidate.normalized for candidate in candidates], axis=1),
                  scores=np.array([candidate.score for candidate in candidates]),
                  concentration=np.array([candidate.concentration if candidate.eligible else np.nan
                                          for candidate in candidates]),
                  coverage=np.array([candidate.coverage for candidate in candidates]),
                  eligible=np.array([candidate.eligible for candidate in candidates]))
    return arrays, candidates
