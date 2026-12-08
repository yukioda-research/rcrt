"""Synthetic-reference smoke check: no private data or model access."""
from pathlib import Path
import importlib.util
import datetime as dt
import json
import numpy as np
p = Path(__file__).parent / "experiments/encompassing_rcrt.py"
s = importlib.util.spec_from_file_location("enc", p)
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
rng = np.random.default_rng(20261115)
n, L = 40, m.L
indices = np.arange(n * L).reshape(n, L)
dates = [str(dt.date(2010, 1, 1) + dt.timedelta(days=i)) for i in range(n * L)]
y = (2 + np.cumsum(rng.normal(0, 0.03, n * L))).reshape(n, L)
W = m.boot_weights(rng, n, 400)
point, boot, _, _ = m.fit_encompassing_single(y, indices, [[dates[i] for i in row] for row in indices], y.copy(), W)
assert all(abs(point[t] - 1) < 1e-8 for t in m.TIERS), point
label, _ = m.gate_from_boot(boot)
assert label == "above_weekly", label
print(json.dumps({"synthetic_only": True, "label": label, "points": point}, sort_keys=True))
