"""Frozen-executable entrypoint for PyInstaller standalone builds."""

import multiprocessing

from mchjong_mortal_adapter.cli import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
