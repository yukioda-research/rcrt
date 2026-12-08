"""Re-run the original calibration on explicitly supplied, hash-checked fixed inputs."""
import argparse
import importlib.util
from pathlib import Path
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--inputs", required=True, type=Path)
p.add_argument("--output", required=True, type=Path)
p.add_argument("--sims", type=int, default=500)
p.add_argument("--bootstrap", type=int, default=1000)
a = p.parse_args()
if a.sims < 1 or a.bootstrap < 2: p.error("positive simulations and at least two bootstrap draws required")
if a.output.exists(): p.error("output directory must be new")
if a.output.resolve().is_relative_to(a.inputs.resolve()) or a.inputs.resolve().is_relative_to(a.output.resolve()):
    p.error("input and output directories must not overlap")
# Validate source inputs before making the output directory; never fetch replacements.
s = importlib.util.spec_from_file_location("enc", Path(__file__).parent / "experiments/encompassing_rcrt.py")
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
m.CANON = a.inputs.resolve()
m.frozen.check_fixed(m.CANON)
a.output.mkdir(parents=True)
m.RES_DIR = a.output.resolve()
m.cmd_calibrate(sims=a.sims, boot_reps=a.bootstrap)
