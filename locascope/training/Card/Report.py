"""The card's report writers, one registered class a report in `REPORTS`: `card` writes, from EVERY complete feature the cache holds for the cells asked for, card.txt
(a section a metric; the unfinished features listed as in progress), card.csv (long) and run.json (the settings, the cache read, each feature's cells and seconds,
the seconds of each slide). A writer is built with the seconds of the slides this process measured (None: a report-only run). The reports are not cached."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from locascope.training.Card.CardConfig import CardConfig, CardRun, DenseConfig
from locascope.training.Card.Contract import Metric, ReportWriter
from locascope.training.Card.FeatureCoae import coae_seconds
from locascope.training.Card.Factors import CardValues, feature_order
from locascope.training.Card.Files import FeatureTable, Gathered, PlacesStore, ScoresStore
from locascope.training.Card.Metrics import METRICS, ROW_COLUMNS, card_table
from locascope.training.Card.Registry import register

REPORTS: Dict[str, Callable[[Optional[Dict[str, float]]], ReportWriter]] = {}      # report name -> builder (given the slide seconds of this process)


def card_header(values: CardValues, run: CardRun) -> List[str]:
    card: CardConfig = run.card
    dense: DenseConfig = run.dense
    got: Gathered = values.gathered
    subset: str = '' if len(got.cells) == got.n_cells else f'; cells {len(got.cells)} of {got.n_cells} (a subset)'
    return [f'CARD ({values.source}): {values.n_places} places, {len(values.cells)} complete feature files; the unit of an interval is the photo (realphoto) or the cell (dense), {card.boot} resamples{subset}',
            f'CARD_RADII {card.radii}, CARD_DIRS {card.dirs}, CARD_NEAR {card.near}, CARD_ROWS x CARD_COLS {card.rows} x {card.cols} (taken whole up to {card.full} lattice '
            f'positions), CARD_POS {card.pos}, CARD_RANKS {card.ranks}, CARD_NREF {card.nref}, CARD_SCALES {card.scales}, CARD_TURNS {card.turns}',
            f'DENSE_SIDE {dense.side}, DENSE_WINDOWS {dense.windows}, DENSE_MIN {dense.min}, DENSE_PAIR {dense.pair}, DENSE_APART {dense.apart}, DENSE_SIMS {dense.sims}, '
            f'DENSE_CONCLUSION {dense.conclusion}, DENSE_GRID_BASE {dense.grid_base}']


@register(REPORTS, 'card')
class CardReport:
    name: str = 'card'

    def __init__(self, slide_seconds: Optional[Dict[str, float]]) -> None:
        self.slide_seconds: Optional[Dict[str, float]] = slide_seconds

    def write(self, values: CardValues, run: CardRun, out: Path) -> List[Path]:
        got: Gathered = values.gathered
        files: List[FeatureTable] = sorted(got.features, key=lambda f: feature_order(f.name))
        frames: Dict[str, pd.DataFrame] = {}
        text: List[str] = card_header(values, run)
        mname: str
        for mname in run.metrics:
            metric: Metric = METRICS[mname](run)
            frames[mname] = metric.rows(values)
            text += ['', metric.title] + card_table(frames[mname]) + metric.notes(values)
        progress: List[str] = [f'{f.name} ({len(f.slides)} of {len(got.cells)} cells)' for f in files if not f.complete]
        if progress:
            text += ['', 'in progress (not in the tables): ' + ', '.join(progress)]
        (out / 'card.txt').write_text('\n'.join(text) + '\n')
        pd.concat([df.assign(metric=m) for m, df in frames.items()], ignore_index=True)[['metric'] + ROW_COLUMNS].to_csv(out / 'card.csv', index=False)
        prev: Dict[str, Any] = json.loads((out / 'run.json').read_text()) if (out / 'run.json').is_file() else {}
        coae: Dict[str, Dict[str, float]] = {label: dict(secs) for label, secs in prev.get('coae_seconds', {}).items()}
        label: str
        secs: Dict[str, float]
        for label, secs in coae_seconds().items():                       # this process's forwards, added to the earlier jobs' (as a feature's `seconds`)
            held: Dict[str, float] = coae.setdefault(label, {})
            k: str
            v: float
            for k, v in secs.items():
                held[k] = float(held.get(k, 0.0)) + v
        (out / 'run.json').write_text(json.dumps(dict(
            versions=dict(CardConfig=CardConfig.VERSION, PlacesStore=PlacesStore.VERSION, ScoresStore=ScoresStore.VERSION), recipe=run.recipe,
            cache=dict(job=got.job, places=got.places),
            config=dict(source=run.source, metrics=list(run.metrics), measured=list(run.features), report_only=run.report_only),
            features={f.name: dict(measures=f.measures, sources=f.sources, cells=f'{len(f.slides)} of {len(got.cells)}', places=len(f.keys), complete=f.complete,
                                   seconds=f.info.get('seconds', 0.0), info=f.info) for f in files},
            slide_seconds=self.slide_seconds if self.slide_seconds is not None else prev.get('slide_seconds', {}), coae_seconds=coae), indent=1))
        print('\n'.join(text), flush=True)
        print('->', out, flush=True)
        return [out / 'card.txt', out / 'card.csv', out / 'run.json']
