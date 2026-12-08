"""Regenerate every table, figure and number macro of the paper and its supplement from results/ (no inputs needed)."""
import subprocess
import sys
from pathlib import Path
here = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(here / "manuscript/shared/make_tables.py")], check=True)
for folder in ("manuscript/shared/tables",):
    print(folder, len(list((here / folder).iterdir())), "files")
