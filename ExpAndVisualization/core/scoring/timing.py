"""Where the time of the score fill goes: seconds (and items done) per stage and per feature. A scorer measures its blocks with `StageClock.time`; `CellScorer.fill` keeps one clock per cell,
prints its `line`, merges it into the clock of the call and prints the call's `table`. Timing only: nothing here touches a score, an array or a record.
With cells loaded ahead (`prefetch`), `read` and `query` run beside the scoring of the cell before: the stages no longer add up to the wall time, which `fill` prints.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Dict, Iterator, List, Tuple

STAGE_READ: str = 'read'            # candidate tiles read (n = tiles); fov: the tiles of the windows read
STAGE_QUERY: str = 'query'          # query tiles made (n = tiles); fov: the query photos made and cut into tiles
STAGE_FRAME: str = 'frame'          # the frame arrays and their write
STAGE_BATCH: str = 'batch'          # the query batch stacked / rotated on the CPU (n = query tiles)
STAGE_SCORE: str = 'score'          # the provider's scoring up to the scores on the host as numpy, the device sync included (n = query tiles)
STAGE_SCATTER: str = 'scatter'      # the scores put into the leaf arrays
STAGE_WRITE: str = 'write'          # write_leaf (n = leaves)
STAGE_TWINS: str = 'twins'          # score_twins as a whole
STAGE_ENCODE: str = 'encode'        # fov: tiles encoded (n = tiles)
STAGE_STATUS: str = 'status'        # the leaf_status checks of the cell
STAGE_WAIT: str = 'wait'            # the scoring thread waiting for the next cell to be loaded (0 when the load ahead keeps up)
STAGES: Tuple[str, ...] = (STAGE_READ, STAGE_QUERY, STAGE_FRAME, STAGE_BATCH, STAGE_SCORE, STAGE_SCATTER, STAGE_WRITE, STAGE_TWINS, STAGE_ENCODE, STAGE_STATUS, STAGE_WAIT)

Key = Tuple[str, str]               # (stage, feature; '' = a stage of the cell, not of a feature)


@dataclass
class StageClock:
    """Seconds and items per (stage, feature)."""
    seconds: Dict[Key, float] = field(default_factory=dict)
    counts: Dict[Key, int] = field(default_factory=dict)

    def add(self, stage: str, feature: str, seconds: float, n: int = 0) -> None:
        """`n` = items done (tiles, query tiles, leaves); summed."""
        key: Key = (stage, feature)
        self.seconds[key] = self.seconds.get(key, 0.0) + seconds
        self.counts[key] = self.counts.get(key, 0) + n

    @contextmanager
    def time(self, stage: str, feature: str = '', n: int = 0) -> Iterator[None]:
        t0: float = perf_counter()
        try:
            yield
        finally:
            self.add(stage, feature, perf_counter() - t0, n)

    def merge(self, other: StageClock) -> None:
        """Add every entry of `other` to this clock."""
        key: Key
        for key in other.seconds:
            self.add(key[0], key[1], other.seconds[key], other.counts[key])

    def ordered(self) -> List[Key]:
        """The keys, the most seconds first."""
        return sorted(self.seconds, key=lambda k: -self.seconds[k])

    @staticmethod
    def name(key: Key) -> str:
        return f'{key[0]}[{key[1]}]' if key[1] else key[0]

    def line(self, title: str) -> str:
        """One line: `timing <title>: <stage>[<feature>] <s> s (<n>), ...`, the most seconds first."""
        parts: List[str] = []
        key: Key
        for key in self.ordered():
            n: int = self.counts[key]
            parts.append(f'{self.name(key)} {self.seconds[key]:.1f} s' + (f' ({n})' if n else ''))
        return f'timing {title}: ' + ', '.join(parts)

    def table(self) -> str:
        """The summary: a row per (stage, feature) with seconds, share of the total, items and seconds per 1000 items; a total row."""
        total: float = sum(self.seconds.values())
        rows: List[str] = [f'{"stage[feature]":<60} {"seconds":>10} {"share %":>8} {"n":>10} {"s/1000 n":>10}']
        key: Key
        for key in self.ordered():
            sec: float = self.seconds[key]
            n: int = self.counts[key]
            share: float = 100.0 * sec / total if total > 0 else 0.0
            per: str = f'{1000.0 * sec / n:.2f}' if n > 0 else ''
            rows.append(f'{self.name(key):<60} {sec:>10.1f} {share:>8.1f} {n if n else "":>10} {per:>10}')
        rows.append(f'{"total":<60} {total:>10.1f} {100.0 if total > 0 else 0.0:>8.1f}')
        return '\n'.join(rows)
