"""Where every figure of the repo is written: one format (raster PNG or vector PDF) and one resolution, set here and nowhere else."""
from __future__ import annotations

import os
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Sequence, Set, Tuple, Union

if TYPE_CHECKING:
    from matplotlib.figure import Figure

#: every raster pixel the repo writes: a raster file, or an image embedded in a vector file
FIGURE_DPI: int = 350
#: the environment variable that picks the format of one run; unset: DEFAULT_FIGURE_FORMAT
FIGURE_FORMAT_ENV: str = 'LOCASCOPE_FIGURE_FORMAT'
DEFAULT_FIGURE_FORMAT: str = 'raster'

#: in a vector file, a scatter or a line with more points than this is embedded as an image (axes, text and legends stay vector)
RASTERIZE_POINTS: int = 2000

#: the text that names what is not drawn (the partial-data note under a figure, and the red lines of z_plane)
MISSING_INK: str = '#c00000'
NOTE_FONT_PT: float = 8.0
NOTE_PAD_PT: float = 6.0          # white space between the figure and the note
NOTE_CHAR_EM: float = 0.6         # the width of an average character in font sizes (a little wide, so a wrapped line stays inside the figure)
NOTE_MIN_CHARS: int = 20


@dataclass(frozen=True)
class FigureFormat:
    suffix: str                                   # with its dot
    rc: Tuple[Tuple[str, Any], ...] = ()          # rcParams this format is written with
    rasterize_dense: bool = False                 # embed the artists of more than RASTERIZE_POINTS points as images


FORMATS: Dict[str, FigureFormat] = {
    'raster': FigureFormat('.png'),
    'vector': FigureFormat('.pdf', (('pdf.fonttype', 42),), True),     # TrueType fonts: no Type 3 fonts in the thesis PDF
}
FIGURE_SUFFIXES: Tuple[str, ...] = tuple(f.suffix for f in FORMATS.values())


def format_of(name: str) -> FigureFormat:
    if name not in FORMATS:
        raise ValueError(f'{FIGURE_FORMAT_ENV}={name!r}: the formats are {sorted(FORMATS)}')
    return FORMATS[name]


FIGURE_FORMAT: FigureFormat = format_of(os.environ.get(FIGURE_FORMAT_ENV, DEFAULT_FIGURE_FORMAT))


def figure_path(stem: Union[str, os.PathLike], fmt: FigureFormat = FIGURE_FORMAT) -> Path:
    """The file a figure of `stem` is written to: `stem` + the format's suffix (appended, never `with_suffix`: stems may hold dots, e.g. xPV2.weightV1)."""
    s: Path = Path(stem)
    if s.suffix.lower() in FIGURE_SUFFIXES:
        raise ValueError(f'{stem}: give the figure without its suffix; {FIGURE_FORMAT_ENV} picks it')
    return s.parent / (s.name + fmt.suffix)


def figure_files(folder: Union[str, os.PathLike], pattern: str = '*') -> List[Path]:
    """The figures in `folder` whose name matches `pattern` + a figure suffix, in either format, sorted."""
    found: Set[Path] = set()
    suffix: str
    for suffix in FIGURE_SUFFIXES:
        found.update(Path(folder).glob(pattern + suffix))
    return sorted(found)


def figure_snapshot(folder: Union[str, os.PathLike]) -> Dict[Path, float]:
    """The modification time of every figure in `folder` (either format), taken before a report draws: the input of `remove_stale_figures`."""
    return {p: p.stat().st_mtime for p in figure_files(folder)}


def remove_stale_figures(folder: Union[str, os.PathLike], before: Dict[Path, float]) -> List[Path]:
    """Draw first, delete after: removes the figures of `before` (a `figure_snapshot` of `folder`) that the run did not write again, so a renamed or reformatted figure does not
    sit next to the new ones. Called only once every new figure exists: a run that fails half way leaves the old figures as they were. Files not in `before` are never touched."""
    removed: List[Path] = []
    path: Path
    mtime: float
    for path, mtime in before.items():
        if path.is_file() and path.stat().st_mtime <= mtime:
            path.unlink()
            removed.append(path)
    return removed


def draw_note(fig: 'Figure', lines: Sequence[str]) -> None:
    """Writes `lines` in MISSING_INK under everything the figure draws, wrapped to the drawn width; the tight save then takes it in."""
    fig.canvas.draw()
    renderer: Any = fig.canvas.get_renderer()
    box: Any = fig.get_tightbbox(renderer)                          # inches
    chars: int = max(NOTE_MIN_CHARS, int(box.width * 72.0 / (NOTE_FONT_PT * NOTE_CHAR_EM)))
    text: str = '\n'.join(textwrap.fill(line, chars, break_long_words=False, break_on_hyphens=False) for line in lines)
    fig.text(box.x0, box.y0 - NOTE_PAD_PT / 72.0, text, transform=fig.dpi_scale_trans, ha='left', va='top', fontsize=NOTE_FONT_PT, color=MISSING_INK)


def rasterize_dense(fig: 'Figure') -> None:
    """Marks every scatter (collection of offsets) and line of more than RASTERIZE_POINTS points of `fig` to be embedded as an image."""
    ax: Any
    collection: Any
    line: Any
    for ax in fig.axes:
        for collection in ax.collections:
            if len(collection.get_offsets()) > RASTERIZE_POINTS:
                collection.set_rasterized(True)
        for line in ax.lines:
            if len(line.get_xdata()) > RASTERIZE_POINTS:
                line.set_rasterized(True)


def tight_box(fig: 'Figure') -> Any:
    """The file holds what the figure draws, cropped to it."""
    return 'tight'


def page_box(fig: 'Figure') -> Any:
    """The file holds the whole canvas at its own size (inches); only a note under the canvas makes it taller, downwards."""
    from matplotlib.transforms import Bbox                             # here: importing this module must not need matplotlib
    fig.canvas.draw()
    renderer: Any = fig.canvas.get_renderer()
    low: float = min(0.0, float(fig.get_tightbbox(renderer).y0))
    return Bbox.from_extents(0.0, low, fig.get_figwidth(), fig.get_figheight())


#: what of the canvas a file holds: `tight` = cropped to what is drawn; `page` = the whole canvas at its own size, grown downwards by a note under it
BOXES: Dict[str, Callable[['Figure'], Any]] = {'tight': tight_box, 'page': page_box}


def write_figure(fig: 'Figure', stem: Union[str, os.PathLike], fmt: FigureFormat, note: Sequence[str] = (), box: str = 'tight') -> Path:
    """`save_figure` with the format given (the tests write both formats); plotting code calls `save_figure`."""
    import matplotlib                                                  # here: importing this module must not need matplotlib
    if box not in BOXES:
        raise ValueError(f'box={box!r}: the boxes are {sorted(BOXES)}')
    path: Path = figure_path(stem, fmt)
    if note:
        draw_note(fig, note)
    if fmt.rasterize_dense:
        rasterize_dense(fig)
    with matplotlib.rc_context(dict(fmt.rc)):
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches=BOXES[box](fig))
    return path


def save_figure(fig: 'Figure', stem: Union[str, os.PathLike], note: Sequence[str] = (), box: str = 'tight') -> Path:
    """Writes `fig` to `stem` + the repo's format at FIGURE_DPI, in the `box` (`tight`: cropped to what it draws; `page`: the whole canvas); `note` (when given) in red under it.
    The caller closes the figure."""
    return write_figure(fig, stem, FIGURE_FORMAT, note, box)
