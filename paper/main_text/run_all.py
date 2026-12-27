"""Rebuild Figs. 3-7 and Table I of the paper: ``python -m paper.main_text.run_all``."""
from __future__ import annotations

from paper.main_text import (
    fig3_topology,
    fig4_accuracy,
    fig5_representative,
    fig6_closed_loop,
    fig7_traffic,
    table1,
)


def main() -> None:
    reports = []
    for module in (fig3_topology, fig4_accuracy, fig5_representative, table1,
                   fig6_closed_loop, fig7_traffic):
        reports += module.main()
    total = sum(len(r.rows) for r in reports)
    different = sum(r.n_different for r in reports)
    print(f"\nMain text: {total} values compared, {different} differ")


if __name__ == "__main__":
    main()
