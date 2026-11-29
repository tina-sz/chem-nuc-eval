"""Module execution entrypoint (`python -m chem_nuc_eval`)."""

import sys

from chem_nuc_eval.cli import main

if __name__ == "__main__":
    sys.exit(main())
