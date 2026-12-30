"""Constants and disc sizes of the rank step, shared by the engines (_rankpolish.py, which describes the step, and _rankpolish_cpu.py)."""
import math
from collections import namedtuple

STEPS = 80
RATE = 0.6               # a step moves a point by rate x |f| / (1 + |f|) local radii (f: its force in units of that radius), falling to 0
CAP = 0.15               # the radius counts at most this many map standard deviations (a large part of a small map otherwise)
K = 15                   # points of the disc whose radius is the unit of a step
SIZES = 60, 1.1          # largest size, ratio of consecutive sizes
WIDE = 100, 120          # sizes of the wide level
STRIDE, WIDE_EVERY, WIDE_GAIN = 2, 4, 4.0
ENTROPY = 1e-3
PUSH = 0.9               # total push over total pull
STRANGE = 20.0           # a point at the edge that is no data neighbour is pushed (1 + STRANGE) times as hard
SLACK = 32               # map neighbours kept beyond the largest rank in use: they are searched once and re-ranked
RERANK = 4               # every so many steps
NEIGHBOURS = max(WIDE)   # data neighbours the step takes

# discs: [(size, lo, hi, weight)], lo..hi the map ranks that set the disc's radius; ranks: map neighbours needed; room: the ranks whose mean
# log distance is the unit of a step. Counts of the wide level are in units of STRIDE.
Discs = namedtuple('Discs', 'discs ranks room')


def ladder(smax, ratio):
    s, out = 1, []
    while s < smax:
        out.append(s); s = max(s + 1, int(round(s * ratio)))
    return out + [smax]


def band(s):
    """Map ranks (0-based, self excluded) whose mean log distance is the radius of the disc of s points."""
    b = min(s // 4, 2)
    return s - 1 - b, s - 1 + b


def slope(s, sizes):
    """c_s of _rankpolish.py for a mean over s neighbours and over `sizes` sizes: 4^-s / B(s, s) / (s sizes)."""
    return math.exp(math.lgamma(2 * s) - 2 * math.lgamma(s) - s * math.log(4.0)) / (s * sizes)


def levels(k, n):
    """(level, wide level) for n points with k data neighbours; the wide level has no discs when the input is too small for it."""
    smax = min(SIZES[0], k, (n - 4) // 2); room = min(K, smax)
    sizes = ladder(smax, SIZES[1])
    wide = [s // STRIDE for s in WIDE if smax < s <= min(k, (n - 4) // 2)]
    if wide and STRIDE * (band(wide[-1])[1] + 1) + 1 >= n:
        wide = []
    total = len(sizes) + len(wide)
    one = lambda ss, gain: [(s, *band(s), gain * slope(s, total)) for s in ss]
    level = Discs(one(sizes, 1.0), max(band(smax)[1], band(room)[1]) + 1, band(room))
    return level, Discs(one(wide, WIDE_GAIN), band(wide[-1])[1] + 1 if wide else 0, band(min(room, wide[-1])) if wide else None)


def candidates(level, wide, n):
    """How many map neighbours of a point to keep for the ranking."""
    return min(n - 1, max(level.ranks, STRIDE * wide.ranks) + SLACK)
