"""Local browser app for running PATES: ``pates-app`` or ``python -m pates.app``."""

from pates.app.server import create_server, main

__all__ = ["create_server", "main"]
