"""Allow ``python -m backend`` to invoke the local backend CLI."""

from .cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
