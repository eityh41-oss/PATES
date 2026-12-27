"""The "paper vs recomputed" table that every script of this folder prints."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Check:
    """One number of the paper next to the recomputed one.

    ``decimals`` is the rounding the paper uses. ``relation`` is ``"="`` for a
    stated value and ``"<="`` or ``">="`` for a stated bound.
    """

    item: str
    paper: float
    value: float
    decimals: int = 2
    relation: str = "="

    @property
    def matches(self) -> bool:
        half = 0.5 * 10.0 ** -self.decimals
        if self.relation == "<=":
            return self.value <= self.paper + half
        if self.relation == ">=":
            return self.value >= self.paper - half
        return abs(self.value - self.paper) <= half + 1e-9


def check_row(item: str, paper, values, decimals: int = 2) -> list[Check]:
    """One check per column of a table row; ``item`` names the row."""
    return [Check(f"{item} [{i + 1}]", p, float(v), decimals)
            for i, (p, v) in enumerate(zip(paper, values, strict=True))]


def show(title: str, checks: list[Check], only_differences: bool = False) -> None:
    """Print the checks of one table or figure and a one-line count."""
    differ = [c for c in checks if not c.matches]
    print(f"\n== {title}: {len(checks) - len(differ)} of {len(checks)} match")
    rows = differ if only_differences else checks
    if not rows:
        return
    width = max(len(c.item) for c in rows)
    print(f"{'item':{width}}  {'paper':>12}  {'recomputed':>12}")
    for c in rows:
        d = c.decimals
        bound = "" if c.relation == "=" else c.relation
        flag = "" if c.matches else "  DIFFERS"
        print(f"{c.item:{width}}  {bound + format(c.paper, f'.{d}f'):>12}  "
              f"{c.value:>12.{d}f}{flag}")
