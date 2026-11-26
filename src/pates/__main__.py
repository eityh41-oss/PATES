"""Allow ``python -m pates`` as an alias of ``pates-run``."""

from pates.cli import main

raise SystemExit(main())
