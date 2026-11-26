"""PATES command-line entry point (``pates-run`` and ``python -m pates``)."""

from __future__ import annotations

from collections.abc import Sequence

from pates._core.cli import pates_main


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``pates-run`` command line.

    Parameters
    ----------
    argv:
        Arguments without the program name; ``None`` reads ``sys.argv[1:]``.

    Returns
    -------
    int
        0 on success. Invalid arguments exit through ``argparse`` with code 2.
    """
    return pates_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
