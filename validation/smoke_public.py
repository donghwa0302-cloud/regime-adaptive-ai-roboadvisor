"""Run against the public bundle without training or loading model weights."""
from pathlib import Path
import json

import pandas as pd
from streamlit.testing.v1 import AppTest

root = Path(__file__).resolve().parents[1]
sample = pd.read_csv(root / "examples/synthetic_regimes.csv")
assert sample.iloc[:, 1:].sum(axis=1).sub(1).abs().max() < 1e-12
table = pd.read_csv(root / "results/14_performance_summary.csv")
assert table.strategy_id.nunique() == 9 and len(table) == 18
assert table.valuation_days.eq(465).all()
app = AppTest.from_file(str(root / "demo_app.py"), default_timeout=30).run()
assert not app.exception and not app.error
app.radio[0].set_value("Frozen research summary").run()
assert not app.exception and len(app.dataframe[0].value) == 9
app.radio[1].set_value("Gross").run()
assert not app.exception and len(app.dataframe[0].value) == 9
print(json.dumps({"synthetic": "PASS", "net": "PASS", "gross": "PASS"}))
