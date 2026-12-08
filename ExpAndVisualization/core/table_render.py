"""A table of text cells as markdown and as a booktabs LaTeX tabular: the one place a cell is escaped, a '**x**' made bold and a formal name made its macro
(core/names.py)."""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

from ExpAndVisualization.core.names import tex_names

Cells = Tuple[List[str], List[List[str]]]          # (header, rows), every cell plain text; '**x**' = bold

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
    head: List[str]
    rows: List[List[str]]
    head, rows = cells
    return ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(row) + ' |' for row in rows]


def tex(cells: Cells, align: str) -> str:
    """A booktabs tabular (\\begin{tabular}{align} \\toprule header \\midrule rows \\bottomrule \\end{tabular}), every cell through tex_cell; `align` has one letter a
    column (else ValueError). Ends with a newline."""
    head: List[str]
    rows: List[List[str]]
    head, rows = cells
    if len(align) != len(head):
        raise ValueError(f'tex: align {align!r} has {len(align)} letters for {len(head)} columns')
    body: List[str] = [' & '.join(tex_cell(c) for c in row) + r' \\' for row in rows]
    return '\n'.join([r'\begin{tabular}{' + align + '}', r'\toprule', ' & '.join(tex_cell(c) for c in head) + r' \\', r'\midrule'] + body
                     + [r'\bottomrule', r'\end{tabular}']) + '\n'
