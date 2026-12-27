"""MODEL: Learned limits (used by the live monitor after it has learned your network)
Learns from: your own normal traffic, plus the generated normal traffic

Idea: a busy network changes all the time. Downloads, video calls and quiet minutes look very different from each
other, so "unusual" alone is no sign of an attack. This model therefore watches only measurements that attacks push
up, learns the highest value each one reaches in normal use, and scores how far traffic goes beyond that limit.
"""
from __future__ import annotations

import numpy as np

from .shared.scoring import Detector, Scaler

# Left out: speed, packet sizes, protocol mix and burstiness. Ordinary use changes them as much as an attack does.
WATCHED = {
    "icmp_share", "icmp_pps", "rst_rate", "stray_rst", "bad_flags", "max_ports", "max_conns", "target_syns", "parallel",
    "tiny_sends", "hosts_tried", "udp_ports", "unasked_pps", "dns_rate", "qname_len", "arp_replies", "arp_conflicts",
    "bcast_pps", "frag_rate", "land", "zero_win", "worst_retrans", "retrans_rate", "upload_bps",
}
HIGHEST = 0.998  # the limit: this share of normal windows stays below it, so in a long recording one odd moment does not set it
MARGIN = 0.7     # room above the limit, in units of a feature's floor (for most rates about 1.25 times the limit)


class LearnedLimits(Detector):
    """Score 0 = typical, 1 = the highest normal value plus some room. The measurement furthest out decides."""

    def __init__(self, feats, own, generated):
        super().__init__(None, Scaler(feats))
        self.watched = np.array([f.key in WATCHED for f in feats])
        logged = self.scaler._log
        self.middle = np.median(logged(own), axis=0)
        top = np.maximum(np.quantile(logged(own), HIGHEST, axis=0, method="higher"),
                         np.quantile(logged(generated), HIGHEST, axis=0, method="higher"))
        self.room = MARGIN * self.scaler.floor
        self.limit = top + self.room

    def parts(self, X):
        """The score of every single measurement."""
        parts = (self.scaler._log(X) - self.middle) / (self.limit - self.middle)
        return np.where(self.watched, parts, 0.0)

    def score(self, X):
        return self.parts(X).max(axis=1)

    def transform(self, X):
        """How far each measurement is beyond its limit. Hides the background, so attack types can be compared."""
        return np.where(self.watched, np.maximum(self.scaler._log(X) - self.limit, 0) / self.room, 0.0)
