"""允许使用 ``python -m backend`` 调用本地后端 CLI。"""

from .cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
