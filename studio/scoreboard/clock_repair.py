"""Repair clock readings that the readings around them prove wrong or missing.

A stretch is repaired only when the clock demonstrably ran straight through it: the trusted readings on
either side are in the same period and the clock fell by as much as the video advanced. Every frame
between then has one possible clock, so a reading that disagrees is a misread and a missing one can be
counted in. When the clock stopped for part of a stretch nothing about the frames between is known
(they may be a replay), so it is left alone. observations.csv keeps the raw readings.
"""
from bisect import bisect_right

MAX_SPAN_SECONDS = 120.0
SLACK_SECONDS = 1.5


def _reading(row):
    try:
        if str(row['valid']).lower() not in ('true', '1'):
            return None
        return float(row['video_seconds']), float(row['clock_seconds']), int(row['period'])
    except (KeyError, TypeError, ValueError):
        return None


def _trusted(readings):
    """Per period, the longest run of readings whose clock never goes back up. A misread cannot join it
    without pushing out the many true readings around it."""
    trusted = set()
    for period in {r[2] for _, r in readings}:
        rows = [(i, r) for i, r in readings if r[2] == period]
        tails, tail_rows, parent = [], [], {}
        for i, (_, clock, _) in rows:
            # Longest non-increasing run of the clock is the longest non-decreasing run of its negative.
            at = bisect_right(tails, -clock)
            parent[i] = tail_rows[at - 1] if at else None
            if at == len(tails):
                tails.append(-clock)
                tail_rows.append(i)
            else:
                tails[at], tail_rows[at] = -clock, i
        i = tail_rows[-1] if tail_rows else None
        while i is not None:
            trusted.add(i)
            i = parent[i]
    return trusted


def repair(observations):
    """Returns the observations in video order with wrong readings dropped and provable gaps counted in,
    and how many of each."""
    rows = sorted((dict(r) for r in observations), key=lambda r: float(r['video_seconds']))
    readings = [(i, r) for i, row in enumerate(rows) if (r := _reading(row)) is not None]
    trusted = _trusted(readings)
    anchors = [(i, r) for i, r in readings if i in trusted]
    rejected = filled = dropped = 0
    for (a, (t0, c0, period)), (b, (t1, c1, next_period)) in zip(anchors, anchors[1:]):
        span = t1 - t0
        if b - a < 2 or next_period != period:
            continue
        if not 0 < span <= MAX_SPAN_SECONDS or abs((c0 - c1) - span) > SLACK_SECONDS:
            # The clock stopped or the video jumped, so the frames between may be a replay of earlier play.
            # They cannot show a time the clock had no time to run down to: that is a misread. A clock that
            # ran down and was then put back by the officials is reachable, and is kept.
            for row in rows[a + 1:b]:
                seen = _reading(row)
                if (seen and seen[2] == period and seen[1] < c1 - SLACK_SECONDS
                        and c0 - seen[1] > seen[0] - t0 + SLACK_SECONDS):
                    row.update(valid='False', transition='rejected')
                    dropped += 1
            continue
        tenths = c0 != int(c0) or c1 != int(c1)
        for row in rows[a + 1:b]:
            clock = c0 - (c0 - c1) * (float(row['video_seconds']) - t0) / span
            seen = _reading(row)
            if seen and abs(seen[1] - clock) <= SLACK_SECONDS:
                continue
            rejected += bool(seen)
            filled += not seen
            row.update(clock_seconds=round(clock, 1) if tenths else float(round(clock)), period=period,
                       valid='True', transition='corrected' if seen else 'filled')
    return rows, {'corrected_readings': rejected, 'filled_readings': filled, 'dropped_readings': dropped}
