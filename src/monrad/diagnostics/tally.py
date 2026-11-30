"""
Stage-3 decode tally for the track-filtering figures (Figs 1, 2, 3).

A :class:`DecodeTally` collects, from the :class:`~monrad.pose.DecodeReport`
of every decoded cluster:

* the gate each cluster stopped at (``reasons``, the Fig 1 funnel input);
* the number of position candidates on each telescope plane (Fig 2);
* the best line-fit χ² of each cluster that reached the χ² search (Fig 3),
  split into those that passed the ``chi2_track`` cut and those that did not.

It holds one float per cluster that reached the χ² search, so it is meant
for one run or one monitor window, not for an unbounded stream.
"""

from collections import Counter
from dataclasses import dataclass, field

from ..pose import DecodeReport

# Fig 2 groups every candidate count at or above this into one "N+" bucket.
CAND_TOP = 5
N_TEL_PLANES = 3


def _plane_counters() -> list[Counter]:
    return [Counter() for _ in range(N_TEL_PLANES)]


@dataclass
class DecodeTally:
    reasons: Counter = field(default_factory=Counter)
    # cand[k][n]: clusters with n candidates on telescope plane k (n capped at
    # CAND_TOP).  Only clusters whose candidates were counted, i.e. not the
    # "ambiguous_cluster" rejects.
    cand: list[Counter] = field(default_factory=_plane_counters)
    chi2_pass: list[float] = field(default_factory=list)
    chi2_fail: list[float] = field(default_factory=list)

    def add(self, report: DecodeReport) -> None:
        self.reasons[report.reason] += 1
        if report.cand_counts is not None:
            for k, n in enumerate(report.cand_counts[:N_TEL_PLANES]):
                self.cand[k][min(int(n), CAND_TOP)] += 1
        if report.chi2 is not None:
            if report.reason == "chi2_track_cut":
                self.chi2_fail.append(float(report.chi2))
            else:
                self.chi2_pass.append(float(report.chi2))

    def update(self, other: "DecodeTally") -> None:
        """Add *other*'s counts into this tally."""
        self.reasons.update(other.reasons)
        for mine, theirs in zip(self.cand, other.cand):
            mine.update(theirs)
        self.chi2_pass.extend(other.chi2_pass)
        self.chi2_fail.extend(other.chi2_fail)

    @property
    def n_clusters(self) -> int:
        return sum(self.reasons.values())

    @property
    def n_with_candidates(self) -> int:
        return sum(self.cand[0].values())
