"""The "paper value next to recomputed value" table printed by every script."""
from __future__ import annotations

import csv

from paper.common.paths import output_file


class Report:
    """Collects ``(item, value in the paper, recomputed value)`` rows.

    Values are compared as printed strings, so each value has to be formatted with
    the number of digits the paper uses.
    """

    def __init__(self, title: str):
        self.title = title
        self.rows: list[tuple[str, str, str]] = []

    def add(self, item: str, paper, recomputed) -> None:
        self.rows.append((item, str(paper), str(recomputed)))

    @property
    def n_different(self) -> int:
        return sum(paper != got for _, paper, got in self.rows)

    def show(self) -> None:
        width = max([len(r[0]) for r in self.rows] + [4])
        print(f"\n{self.title}: paper vs recomputed")
        print(f"{'item':<{width}}  {'paper':>16}  {'recomputed':>16}")
        for item, paper, got in self.rows:
            flag = "" if paper == got else "  <-- differs"
            print(f"{item:<{width}}  {paper:>16}  {got:>16}{flag}")
        print(f"{len(self.rows)} values, {self.n_different} differ")

    def save(self, name: str) -> None:
        with open(output_file("reports", f"{name}.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["item", "paper", "recomputed"])
            writer.writerows(self.rows)

    def finish(self, name: str) -> Report:
        self.show()
        self.save(name)
        return self
