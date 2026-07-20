"""Map PnL vs entry time — standalone (clobber-proof), writes a plain txt.
Coarse grid + modest day range for a fast first curve; widen once the shape
is clear. Run: analysis/.venv/bin/python analysis/entry_sweep.py"""
from pathlib import Path
import backtest_lib as B

BASE = dict(
    hold_secs=15 * 60, buy_sol=0.05, fee=0.01, take_profit=1.5, stop_loss=None,
    pump=1.5, use_smart=False, thresholds=[0.99, 0.97, 0.95, 0.90],
    n_estimators=150, max_depth=3,
    train=["20260701..20260703"], test=["20260704..20260705"], rebuild=False,
)
GRID = [15, 30, 45, 60, 90, 120]

print(f"entry-time sweep: grid={GRID}, {BASE['buy_sol']} SOL, TP {BASE['take_profit']}, "
      f"SL {BASE['stop_loss']}", flush=True)
df = B.sweep_entry_times(BASE, GRID)
out = Path(__file__).resolve().parent.parent / "data" / "entry_sweep_result.txt"
out.write_text(df.to_string(index=False))
print("\n" + df.to_string(index=False))
print(f"\nwrote {out}")
