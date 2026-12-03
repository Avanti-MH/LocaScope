"""What a report has data for: the groups of an experiment (what the reader compares), the groups that lack data (a score file, a source, a probe), the tables and figures
narrowed to the groups that are left, and the text that names the missing ones (table.md head, figure note, log). Pure: no file is read here."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

from ExpAndVisualization.core.card.cells import row_feature
from ExpAndVisualization.core.card.tables import TABLE_WHOLE, TableSpec
from ExpAndVisualization.core.figures import FigureSpec

MIN_GROUPS: int = 3       # a report with a group missing is written only when at least this many groups are left (user, 2026-12-03)
PARTIAL_RC: int = 3       # the exit code of a report written from partial data (0 = complete, 1 = failed, 2 = usage)
#: the `Lack.short` texts that are counted (one a file); every other short text is listed once
COUNTED: Tuple[str, ...] = ('score file', 'twin score file')

Groups = Tuple[Tuple[str, Tuple[str, ...]], ...]      # (group name, its feature specs)


@dataclass(frozen=True)
class Lack:
    """One thing a feature lacks: `what` is the full text for the log (a path, a source, a probe's text); `short` is the figure's wording."""
    feature: str
    what: str
    short: str


@dataclass(frozen=True)
class Availability:
    groups: Groups                         # every group, in declaration order
    dropped: Tuple[str, ...]               # group names with a lack, in `groups` order
    lacks: Tuple[Lack, ...]

    @property
    def partial(self) -> bool:
        return bool(self.dropped)

    @property
    def dropped_features(self) -> FrozenSet[str]:
        """The features of the dropped groups."""
        return frozenset(f for g, fs in self.groups if g in self.dropped for f in fs)

    @property
    def kept(self) -> Tuple[str, ...]:
        """The names of the groups left."""
        return tuple(g for g, _ in self.groups if g not in self.dropped)

    def group_of(self, feature: str) -> str:
        g: str
        fs: Tuple[str, ...]
        for g, fs in self.groups:
            if feature in fs:
                return g
        raise ValueError(f'{feature!r} is in no group')


def resolve_groups(features: Sequence[str], declared: Groups) -> Groups:
    """The declared groups, then a group of its own (named by its spec) for every feature in none."""
    seen: Dict[str, str] = {}
    g: str
    fs: Tuple[str, ...]
    f: str
    for g, fs in declared:
        for f in fs:
            if f not in features:
                raise ValueError(f'group {g!r}: {f!r} is not a feature of the experiment')
            if f in seen:
                raise ValueError(f'{f!r} is in groups {seen[f]!r} and {g!r}')
            seen[f] = g
    out: List[Tuple[str, Tuple[str, ...]]] = list(declared)
    out += [(f, (f,)) for f in features if f not in seen]
    return tuple(out)


def availability_of(groups: Groups, lacks: Sequence[Lack]) -> Availability:
    """A group with a feature that lacks anything is dropped whole."""
    bad: Set[str] = {lack.feature for lack in lacks}
    dropped: Tuple[str, ...] = tuple(g for g, fs in groups if any(f in bad for f in fs))
    return Availability(groups, dropped, tuple(lacks))


def enough(av: Availability) -> bool:
    """Whether a report is written: nothing is dropped, or at least MIN_GROUPS groups are left."""
    return not av.partial or len(av.kept) >= MIN_GROUPS


def table_needs(spec: TableSpec) -> FrozenSet[str]:
    """The features without which the table is not the table it says: those of `pair`, `echo`, `against`, and all of `features` for a TABLE_WHOLE table."""
    need: Set[str] = {row_feature(r) for r in spec.pair} | set(spec.echo) | set(spec.against)
    if TABLE_WHOLE[spec.table]:
        need |= set(spec.features)
    return frozenset(need)


def narrow_table(spec: TableSpec, av: Availability) -> Optional[TableSpec]:
    """None when the table needs a dropped feature; else the spec with `features` narrowed to the groups left (the same object when nothing is dropped: complete reports unchanged)."""
    if not av.partial:
        return spec
    if table_needs(spec) & av.dropped_features:
        return None
    if not spec.features:
        return spec
    return replace(spec, features=tuple(f for f in spec.features if f not in av.dropped_features))


def narrow_figure(spec: FigureSpec, dropped: FrozenSet[str]) -> FigureSpec:
    """The spec without the dropped features in `rows`, `cells`, `pairs`, `marked` and `features` (the same object when nothing is dropped)."""
    if not dropped:
        return spec

    def keep(f: str) -> bool:
        return f not in dropped

    cells: Tuple[Tuple[str, ...], ...] = tuple(tuple(f for f in row if keep(f)) for row in spec.cells)
    return replace(spec,
                   rows=tuple(r for r in spec.rows if keep(row_feature(r))),          # a pattern's feature part ('sig:lp-*') is never a dropped spec: kept
                   cells=tuple(row for row in cells if row),
                   pairs=tuple(p for p in spec.pairs if keep(p[0]) and keep(p[1])),
                   marked=tuple(f for f in spec.marked if keep(f)),
                   features=tuple(f for f in spec.features if keep(f)))


def label(g: str, labels: Mapping[str, str]) -> str:
    """A group named by a feature spec reads as its legend name."""
    return labels.get(g, g)


def short_of(av: Availability, g: str) -> str:
    """'2 score files; source photo:raw' -- the lacks of the group's features, counted (files) or listed once (the figure's wording)."""
    features: Tuple[str, ...] = next(fs for name, fs in av.groups if name == g)
    counts: Dict[str, int] = {}
    lack: Lack
    for lack in av.lacks:
        if lack.feature in features:
            counts[lack.short] = counts.get(lack.short, 0) + 1
    parts: List[str] = []
    short: str
    n: int
    for short, n in counts.items():
        if short in COUNTED:
            parts.append(f'{n} {short}{"s" if n > 1 else ""}')
        else:
            parts.append(short)
    return '; '.join(parts)


def note_lines(av: Availability, labels: Mapping[str, str]) -> List[str]:
    """The red note under a figure (English)."""
    missing: str = '; '.join(f'{label(g, labels)} ({short_of(av, g)})' for g in av.dropped)
    return [f'PARTIAL DATA: drawn from {len(av.kept)} of {len(av.groups)} groups. Missing, not drawn: {missing}.']


def partial_head(av: Availability, skipped: Sequence[Tuple[str, FrozenSet[str]]], labels: Mapping[str, str]) -> str:
    """The block at the top of table.md (before REPORT_HEADER); `skipped` is (table name, the features it needs) per table not written."""
    lines: List[str] = [f'**PARTIAL REPORT.** {len(av.kept)} of {len(av.groups)} groups have data; the missing groups are in no table, no figure and no verdict.', '']
    lines += [f'- MISSING {label(g, labels)}: {short_of(av, g)}' for g in av.dropped]
    name: str
    need: FrozenSet[str]
    for name, need in skipped:
        lines.append(f'- SKIPPED `{name}`: needs {", ".join(sorted({label(av.group_of(f), labels) for f in need & av.dropped_features}))}')
    return '\n'.join(lines)


def log_lines(exp_name: str, av: Availability) -> List[str]:
    """One line a lack, full text (paths): `MISSING <exp>: group <g>: <feature>: <what>`."""
    return [f'MISSING {exp_name}: group {av.group_of(lack.feature)}: {lack.feature}: {lack.what}' for lack in av.lacks]


def rc_rank(rc: int) -> Tuple[bool, bool, int]:
    """The severity of an exit code: 0 < PARTIAL_RC < any other."""
    return rc != 0, rc != PARTIAL_RC, rc


def worst_rc(a: int, b: int) -> int:
    return max(a, b, key=rc_rank)
