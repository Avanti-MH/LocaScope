"""The factor card's command line: one recipe (`CardConfig.CARD_RUNS`: realphoto, dense), the features asked for, the data files the driver names; the
resolved settings are printed one line an item, then the run is made (not with --report-only) and the reports of the recipe are written (not with
--measure-only). The places and scores are kept in the cache (`Files`: `result/cache/<job>/slide=*/.../stage1=oracle/stage2/`); the reports go to --out.

    python -m locascope.training.Card.run --recipe realphoto --features fm:gigapath-cls,phase:lp --samples <samples.csv> \\
        --reference <card_reference.tsv> --out <dir> [--slides 0,15] [--report-only | --measure-only] [--cache-job <job>]
"""
from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from locascope.core.cache.Cache import Address
from locascope.paths import job_name
from locascope.training import Card
from locascope.training.Card.CardConfig import CARD_RUNS, CardConfig, CardRun
from locascope.training.Card.Factors import CardValues, card_values
from locascope.training.Card.Files import PlacesStore, ScoresStore
from locascope.training.Card.Runner import card_run


def parse_args() -> argparse.Namespace:
    ap: argparse.ArgumentParser = argparse.ArgumentParser(description='The factor card.')
    ap.add_argument('--recipe', required=True, choices=sorted(CARD_RUNS))
    ap.add_argument('--features', default='', help='comma-separated feature specs (fm:gigapath-cls, phase:lp, coae:<dir>:@card, ...)')
    ap.add_argument('--slides', default='', help='comma-separated indices into the source\'s slides (a trial); default every one')
    ap.add_argument('--report-only', action='store_true', help='no measuring: the reports from the cache (--features says which features they cover)')
    ap.add_argument('--measure-only', action='store_true', help='measure and write the cache, no report')
    ap.add_argument('--cache-job', default='', help='the cache job the places and scores are read from and written to (default: this job)')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--samples', type=Path, default=None, help='the sample list (realphoto)')
    ap.add_argument('--reference', type=Path, default=None, help='the reference tsv of the agree checks')
    return ap.parse_args()


def run_of(args: argparse.Namespace) -> CardRun:
    """The recipe of `--recipe` with the driver's choices put in."""
    if args.report_only and args.measure_only:
        raise ValueError('--report-only and --measure-only exclude each other: nothing would be done')
    base: CardRun = CARD_RUNS[args.recipe]
    features: Tuple[str, ...] = tuple(f.strip() for f in args.features.split(',') if f.strip()) or base.features
    slides: Optional[Tuple[int, ...]] = tuple(int(i) for i in args.slides.split(',')) if args.slides else None
    if not args.features:
        raise ValueError('the features must be asked for (--features): to measure them, or to report on them (--report-only)')
    return replace(base, features=features, slides=slides, report_only=args.report_only, measure_only=args.measure_only, out=args.out,
                   cache_job=args.cache_job or None, card=replace(base.card, card_reference=args.reference),
                   photos=replace(base.photos, samples=args.samples))


def settings_lines(obj: Any, prefix: str = '') -> List[str]:
    """The settings of a run, one `name = value` a line (a nested dataclass one level down, `name.field = value`)."""
    lines: List[str] = []
    f: Any
    for f in fields(obj):
        value: Any = getattr(obj, f.name)
        if is_dataclass(value):
            lines += settings_lines(value, f'{prefix}{f.name}.')
        else:
            lines.append(f'{prefix}{f.name} = {value}')
    return lines


def main() -> None:
    run: CardRun = run_of(parse_args())
    job: str = run.cache_job or job_name('Card')
    print('======== the card ========', flush=True)
    print(f'card_version = {CardConfig.VERSION}', flush=True)
    print(f'places_store_version = {PlacesStore.VERSION}', flush=True)
    print(f'scores_store_version = {ScoresStore.VERSION}', flush=True)
    print(f'cache = {Address(job).root}', flush=True)
    print('\n'.join(settings_lines(run)), flush=True)
    print('==========================', flush=True)
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    assert run.out is not None
    run.out.mkdir(parents=True, exist_ok=True)
    seconds: Optional[Dict[str, float]] = None if run.report_only else card_run(run, device)
    if run.measure_only:
        return
    values: CardValues = card_values(run, device)[0]
    name: str
    for name in run.reports:
        Card.REPORTS[name](seconds).write(values, run, run.out)


if __name__ == '__main__':
    main()
