"""The thesis's formal names of the methods in result tables, and the LaTeX macro of each (thesis/main.tex defines them; thesis/sections/appendix.tex `tab:names`
maps them to the code's identifiers). The ONE place a table generator learns them: a rename in the thesis changes main.tex only."""
from __future__ import annotations

import re
from typing import Dict, List

#: formal name -> the macro that prints it in the thesis (with {} so a following space stays)
TEX_MACROS: Dict[str, str] = {
    'Sliding-Window Retrieval': r'\slidewin{}', 'Phase-Tile Retrieval': r'\phasetiles{}', 'Exhaustive Scan': r'\FullScan{}',
    'Cascaded Verification': r'\cascade{}', 'NCC Early Stopping': r'\nccstop{}', 'WinViT': r'\WinViT{}', 'WinConv': r'\WinConv{}', 'CoAE': r'\CoAE{}'}
ORDER: List[str] = sorted(TEX_MACROS, key=len, reverse=True)          # longest first: no name is replaced inside a longer one


def tex_names(text: str) -> str:
    """`text` (already escaped) with every formal name, not inside a longer word, replaced by its macro."""
    name: str
    for name in ORDER:
        text = re.sub(rf'(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])', lambda m, n=name: TEX_MACROS[n], text)
    return text
