"""Command line: bikecast backtest | forecast | serve."""

from __future__ import annotations

import argparse
import sys


def cmd_backtest(args) -> int:
    from .backtest import REPORTS, run

    result = run(max_iter=args.max_iter)
    chosen = result["chosen"]
    rep = result["report_h2_2012"]
    print(f"chosen on Jan-Jun 2012: {chosen}")
    for name, s in rep.items():
        cov = f"  80% interval coverage {s['interval_80_coverage']:.1%}" if "interval_80_coverage" in s else ""
        print(f"  Jul-Dec 2012  {name:<24} MAE {s['mae']:6.1f}  WAPE {s['wape']:.3f}{cov}")
    print(f"improvement over same-hour-last-week: {result['improvement_vs_naive_last_week']:.1%}")
    print(f"report: {REPORTS / 'backtest.md'}")
    gate = 1 - result["improvement_vs_naive_last_week"]
    if args.max_mae_ratio is not None and gate > args.max_mae_ratio:
        print(
            f"QUALITY GATE FAILED: MAE is {gate:.0%} of the naive baseline's (limit {args.max_mae_ratio:.0%})",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_forecast(args) -> int:
    from . import api

    api.load(max_iter=args.max_iter)
    out = api.forecast(__import__("datetime").date.fromisoformat(args.date))
    print(f"{out['date']}  forecast {out['day_total']['forecast']:,}  actual {out['day_total']['actual']:,}")
    for h in out["hours"]:
        band = f"[{h['low_80']:5.0f}, {h['high_80']:5.0f}]"
        print(f"  {h['hour']:02d}:00  {h['forecast']:6.0f}  {band}  actual {h['actual']}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("bikecast.api:app", host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bikecast", description="Day-ahead hourly bike demand forecasting.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backtest", help="compare models month by month and write reports/")
    b.add_argument("--max-iter", type=int, default=500)
    b.add_argument("--max-mae-ratio", type=float, help="exit 1 if MAE is above this share of the naive baseline's")
    f = sub.add_parser("forecast", help="forecast one held-out day (2012-07-01 to 2012-12-31)")
    f.add_argument("date")
    f.add_argument("--max-iter", type=int, default=500)
    s = sub.add_parser("serve", help="run the forecast API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    args = p.parse_args(argv)
    return {"backtest": cmd_backtest, "forecast": cmd_forecast, "serve": cmd_serve}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
