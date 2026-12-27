"""Rebuild everything about the synthetic feeders: ``python -m paper.feeders.run_all``."""
from __future__ import annotations

from paper.feeders import detection, hosting, soc_variation


def main() -> None:
    reports = detection.main() + soc_variation.main() + hosting.main()
    total = sum(len(r.rows) for r in reports)
    different = sum(r.n_different for r in reports)
    print(f"\nFeeders: {total} values compared, {different} differ")


if __name__ == "__main__":
    main()
