"""Tests for the cryoscope protocol."""

import numpy as np
import pytest
from conftest import PATH_TESTING_DATA
from qibocal.protocols.flux_dependence.cryoscope import (
    MIN_OFFSET_DURATION,
    CryoscopeData,
    CryoscopeResults,
    PaddedRectangular,
    _duration_chunks,
    _fit,
)

from qibolab import Rectangular


def test_plain_rectangular_chunks_split_short_durations():
    """Only the short durations need waveforms, so they go in a sweep of their own."""
    durations = np.arange(4, 200, dtype=float)
    short, rest = _duration_chunks(durations, padded=False)
    assert short.tolist() == [4.0, 5.0, 6.0, 7.0]
    assert rest[0] == MIN_OFFSET_DURATION
    assert np.concatenate([short, rest]).tolist() == durations.tolist()


def test_plain_rectangular_chunks_without_short_durations():
    durations = np.arange(8, 200, dtype=float)
    (chunk,) = _duration_chunks(durations, padded=False)
    assert chunk.tolist() == durations.tolist()


def test_padded_chunks_limit_the_total_length():
    durations = np.arange(4, 200, dtype=float)
    chunks = _duration_chunks(durations, padded=True, max_samples=1000)
    assert len(chunks) > 1
    assert all(c.sum() <= 1000 for c in chunks)
    assert np.concatenate(chunks).tolist() == durations.tolist()


def test_envelopes_are_exported():
    assert Rectangular is not None
    assert PaddedRectangular(padding_samples=3).i(5).tolist() == [0, 0, 0, 1, 1]


# TODO: upload a data example.
@pytest.mark.skip()
def test_cryoscope_fit():
    results_folder = PATH_TESTING_DATA / "cryoscope-0"
    data = CryoscopeData.load(results_folder)
    assert data is not None
    expected = CryoscopeResults.load(results_folder)
    assert expected is not None
    fitted = _fit(data)

    qubit = 0  # the data contains only qubit 0
    assert fitted.fir_taps[qubit] == pytest.approx(expected.fir_taps[qubit])
    assert fitted.exp_amplitude[qubit] == pytest.approx(expected.exp_amplitude[qubit])
    assert fitted.tau[qubit] == pytest.approx(expected.tau[qubit])
