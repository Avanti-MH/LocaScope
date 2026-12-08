"""A table of text cells as markdown and as a booktabs LaTeX tabular: the one place a cell is escaped, a '**x**' made bold and a formal name made its macro
(core/names.py)."""
from __future__ import annotations

import re
from typing import Dict, List, NamedTuple, Tuple

from ExpAndVisualization.core.names import tex_names


class Cells(NamedTuple):
    """A table of plain text cells ('**x**' = bold): the header, the rows, and optionally an upper header of (label, columns spanned) groups covering every column."""
    head: List[str]
    rows: List[List[str]]
    groups: List[Tuple[str, int]] = []

#: the characters of a cell LaTeX needs written another way (plus the symbols the layouts write)
TEX_ESCAPES: Dict[str, str] = {'\\': r'\textbackslash{}', '_': r'\_', '%': r'\%', '&': r'\&', '#': r'\#', '$': r'\$',
                               '≥': r'$\ge$', '—': '---', '✓': r'\checkmark', '✗': r'$\times$', '×': r'$\times$', '±': r'$\pm$'}
BOLD: re.Pattern = re.compile(r'\*\*(.+?)\*\*')


def tex_escape(text: str) -> str:
    """`text` with the LaTeX special characters of table cells escaped."""
    return ''.join(TEX_ESCAPES.get(ch, ch) for ch in text)


def tex_cell(text: str) -> str:
    """A cell as LaTeX: escaped, '**x**' -> \\textbf{x}, the formal names -> their macros (names.tex_names)."""
    return tex_names(BOLD.sub(r'\\textbf{\1}', tex_escape(text)))


def markdown(cells: Cells) -> List[str]:
    """'| a | b |' lines: the header, the separator, a line a row."""
    head: List[str] = Cells(*cells).head
    rows: List[List[str]] = Cells(*cells).rows
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(row) + ' |' for row in rows]


def group_lines(groups: List[Tuple[str, int]], n_cols: int) -> List[str]:
    """The upper header of a tabular: a \\multicolumn line (an empty label a space), then a \\cmidrule under each non-empty group; ValueError when the groups do not span
    `n_cols` columns."""
    if sum(span for _, span in groups) != n_cols:
        raise ValueError(f'tex: groups {groups} span {sum(span for _, span in groups)} of {n_cols} columns')
    labels: List[str] = [r'\multicolumn{' + str(span) + r'}{c}{' + (tex_cell(label) if label else ' ') + '}' for label, span in groups]
    rules: List[str] = []
    first: int = 1
    label: str
    span: int
    for label, span in groups:
        if label:
            rules.append(r'\cmidrule(lr){' + f'{first}-{first + span - 1}' + '}')
        first += span
    return [' & '.join(labels) + r' \\'] + rules


def tex(cells: Cells, align: str) -> str:
    """A booktabs tabular (\\begin{tabular}{align} \\toprule [upper header] header \\midrule rows \\bottomrule \\end{tabular}), every cell through tex_cell; `align` has one
    letter a column (else ValueError). Ends with a newline."""
    head: List[str] = Cells(*cells).head
    rows: List[List[str]] = Cells(*cells).rows
    groups: List[Tuple[str, int]] = Cells(*cells).groups
    if len(align) != len(head):
        raise ValueError(f'tex: align {align!r} has {len(align)} letters for {len(head)} columns')
    body: List[str] = [' & '.join(tex_cell(c) for c in row) + r' \\' for row in rows]
    upper: List[str] = group_lines(groups, len(head)) if groups else []
    return '\n'.join([r'\begin{tabular}{' + align + '}', r'\toprule'] + upper + [' & '.join(tex_cell(c) for c in head) + r' \\', r'\midrule'] + body
                     + [r'\bottomrule', r'\end{tabular}']) + '\n'
