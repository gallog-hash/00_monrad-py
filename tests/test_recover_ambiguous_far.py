"""Ambiguous-hit recovery with the probe 5000 mm away (DESIGN.md §8.9).

The track error at the probe (about 23 mm per axis) exceeds the 20 mm distance
to the closest ghost candidate, so many choices are wrong.  Recovery must
still improve the pose, but its errors are known to be underestimated.
"""

import dataclasses
import logging

import numpy as np
import pytest
from test_recover_ambiguous import _decode, _recover, _track_index

from monrad.alignment import AlignmentCorrection
from monrad.pose import fit_probe_pose
from monrad.synthetic.generate import Z_TEL, generate

Z_P = 5000.0
DIST_MM = 80.0  # above 3 sigma of the track error


def _params(pose):
    return np.array([pose.t_x, pose.t_y, pose.theta, pose.z_p])


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """(truth, decoded, seed pose) of independent datasets, ~11 seeds each."""
    out = []
    for seed in range(8):
        truth = generate(
            tmp_path_factory.mktemp("far"),
            t_x=300.0,
            t_y=300.0,
            theta=0.3,
            z_p=Z_P,
            n_tracks=10_000,
            seed=seed,
            probe_ambiguous_rate=0.86,
        )
        dec = _decode(truth)
        out.append(
            (truth, dec, fit_probe_pose(dec[0], Z_TEL, AlignmentCorrection.identity()))
        )
    return out


def test_far_probe_recovery_improves_the_pose(runs):
    err_seed, err_rec, pulls, wrong = [], [], [], []
    for truth, dec, seed in runs:
        rec = _recover(dec, seed, max_dist_mm=DIST_MM)
        assert rec.accepted, rec.reason
        assert rec.pose.n_inliers > 3 * seed.n_inliers
        err_seed.append(_params(seed) - truth["pose"])
        err_rec.append(_params(rec.pose) - truth["pose"])
        pulls.append(err_rec[-1] / np.sqrt(np.diag(rec.pose.cov)))
        for co in rec.recovered:
            cu, cv = truth["probe_hits"][_track_index(co)]
            off = np.hypot(co.u - (cu + 0.5) * 10, co.v - (cv + 0.5) * 10)
            wrong.append(off > 7.5)

    def rms(x):
        return np.sqrt(np.mean(np.square(x), axis=0))

    # 120 datasets: error ratio 0.39-0.51 per parameter, pull widths 1.2-1.5,
    # 38 % wrong choices.
    ratio = rms(err_rec) / rms(err_seed)
    assert np.exp(np.mean(np.log(ratio))) < 0.8
    assert rms(np.ravel(pulls)) < 2.2
    assert 0.25 < np.mean(wrong) < 0.5


def test_far_probe_default_distance_warns(runs, caplog):
    _truth, dec, seed = runs[0]
    with caplog.at_level(logging.WARNING):
        assert _recover(dec, seed).accepted
    assert "underestimated" in caplog.text


def test_far_probe_warns_at_a_wide_distance_too(runs, caplog):
    _truth, dec, seed = runs[0]
    with caplog.at_level(logging.WARNING):
        assert _recover(dec, seed, max_dist_mm=DIST_MM).accepted
    assert "spacing of candidates" in caplog.text
    assert "matching distance is below" not in caplog.text


def test_far_probe_wrong_seed_is_not_confirmed(runs):
    for _truth, dec, seed in runs:
        bad = dataclasses.replace(seed, t_x=seed.t_x + 90, t_y=seed.t_y - 70)
        rec = _recover(dec, bad)
        assert not rec.accepted and rec.pose is bad
