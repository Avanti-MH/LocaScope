"""What every test file shares: a list of checks, each printed as PASS / FAIL, and the exit code."""
from __future__ import annotations

from typing import List


class Checks:
    def __init__(self, name: str) -> None:
        self.name: str = name
        self.failed: List[str] = []
        self.n: int = 0

    def ok(self, cond: bool, what: str) -> None:
        self.n += 1
        print(f'{"PASS" if cond else "FAIL"}  {self.name}: {what}', flush=True)
        if not cond:
            self.failed.append(what)

    def close(self, a: float, b: float, tol: float, what: str) -> None:
        self.ok(abs(a - b) <= tol, f'{what} ({a:.6g} vs {b:.6g}, tol {tol:g})')

    def finish(self) -> int:
        print(f'{self.name}: {self.n - len(self.failed)} of {self.n} checks passed', flush=True)
        return 1 if self.failed else 0
