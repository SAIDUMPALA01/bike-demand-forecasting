"""Rolling-origin backtest: for each month, train on everything before it, forecast it.

2012 is split in two. January to June chooses the model, and July to December is
reported once, after the choice is made. Each fold trains only on hours before the
month it forecasts, so no future data reaches the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEFAULT_PATH, ROOT, TARGET, prepare, wape
from .models import GBMForecaster, candidates

SELECT_MONTHS = [f"2012-{m:02d}" for m in range(1, 7)]
REPORT_MONTHS = [f"2012-{m:02d}" for m in range(7, 13)]
REPORTS = ROOT / "reports"


def folds(df: pd.DataFrame, months: list[str]):
    for month in months:
        start = pd.Timestamp(f"{month}-01")
        end = start + pd.offsets.MonthBegin(1)
        yield month, df[df.index < start], df[(df.index >= start) & (df.index < end)]


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(np.mean(np.abs(y - p))), 2),
        "rmse": round(float(np.sqrt(np.mean((y - p) ** 2))), 2),
        "wape": round(wape(y, p), 4),
        "bias": round(float(np.mean(p - y)), 2),
    }


def evaluate(df: pd.DataFrame, model_factory, months: list[str]) -> tuple[dict, pd.DataFrame]:
    parts = []
    for month, train, test in folds(df, months):
        model = model_factory().fit(train)
        part = pd.DataFrame({"actual": test[TARGET], "forecast": model.predict(test), "month": month})
        if getattr(model, "intervals", False):
            part["low"], part["high"] = model.predict_interval(test)
        parts.append(part)
    out = pd.concat(parts)
    result = scores(out["actual"].to_numpy(), out["forecast"].to_numpy())
    if "low" in out:
        inside = (out["actual"] >= out["low"]) & (out["actual"] <= out["high"])
        result["interval_80_coverage"] = round(float(inside.mean()), 4)
        result["interval_80_mean_width"] = round(float((out["high"] - out["low"]).mean()), 1)
    return result, out


def run(data_path: str | Path = DEFAULT_PATH, reports_dir: Path | None = REPORTS, max_iter: int = 500) -> dict:
    df = prepare(data_path)
    makers = {m.name: (lambda m=m: m) for m in candidates()}
    makers["gbm_ratio"] = lambda: GBMForecaster(max_iter=max_iter)
    makers["gbm_ratio_with_weather"] = lambda: GBMForecaster(use_weather=True, max_iter=max_iter)

    selection = {name: evaluate(df, make, SELECT_MONTHS)[0] for name, make in makers.items()}
    deployable = {n: s for n, s in selection.items() if "weather" not in n}
    chosen = min(deployable, key=lambda n: deployable[n]["mae"])

    report = {}
    for name in ("naive_last_week", chosen, "gbm_ratio_with_weather"):
        if name.startswith("gbm"):
            weather = "weather" in name
            res, frame = evaluate(
                df, lambda w=weather: GBMForecaster(use_weather=w, intervals=True, max_iter=max_iter), REPORT_MONTHS
            )
        else:
            res, frame = evaluate(df, makers[name], REPORT_MONTHS)
        report[name] = res
        if name == chosen:
            chosen_frame = frame

    by_hour = (
        chosen_frame.assign(err=(chosen_frame["forecast"] - chosen_frame["actual"]).abs(), hour=chosen_frame.index.hour)
        .groupby("hour")[["err", "actual"]]
        .mean()
        .round(1)
    )
    result = {
        "data": {"hours": len(df), "from": str(df.index.min()), "to": str(df.index.max())},
        "selection_h1_2012": selection,
        "chosen": chosen,
        "report_h2_2012": report,
        "improvement_vs_naive_last_week": round(1 - report[chosen]["mae"] / report["naive_last_week"]["mae"], 4),
        "mae_by_hour_h2_2012": {int(h): float(r["err"]) for h, r in by_hour.iterrows()},
    }
    if reports_dir is not None:
        write_reports(result, chosen_frame, reports_dir)
    return result


def write_reports(result: dict, frame: pd.DataFrame, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "backtest.json").write_text(json.dumps(result, indent=2))
    sel, rep, chosen = result["selection_h1_2012"], result["report_h2_2012"], result["chosen"]
    lines = [
        "# Backtest report",
        "",
        f"Hourly data {result['data']['from']} to {result['data']['to']} ({result['data']['hours']:,} hours "
        "with full history). Day-ahead forecasts, monthly rolling origin.",
        "",
        "## Model selection: January to June 2012",
        "",
        "| Model | MAE | RMSE | WAPE | Bias |",
        "|---|---|---|---|---|",
        *[f"| {n} | {s['mae']:.1f} | {s['rmse']:.1f} | {s['wape']:.3f} | {s['bias']:+.1f} |" for n, s in sel.items()],
        "",
        f"Chosen (lowest MAE without future weather): **{chosen}**",
        "",
        "## Held-out report: July to December 2012",
        "",
        "| Model | MAE | RMSE | WAPE | 80% interval coverage |",
        "|---|---|---|---|---|",
        *[
            f"| {n} | {s['mae']:.1f} | {s['rmse']:.1f} | {s['wape']:.3f} | "
            f"{s.get('interval_80_coverage', float('nan')):.1%} |".replace("nan%", "-")
            for n, s in rep.items()
        ],
        "",
        f"{chosen} cuts MAE by {result['improvement_vs_naive_last_week']:.1%} versus the same hour last week.",
        "gbm_ratio_with_weather uses the weather that actually happened, so it is an upper bound, "
        "not a deployable model.",
    ]
    (reports_dir / "backtest.md").write_text("\n".join(lines) + "\n")
    plot(frame, result, reports_dir / "forecast_week.png")


def plot(frame: pd.DataFrame, result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    week = frame.loc["2012-09-10":"2012-09-16 23:00"]
    by_hour = result["mae_by_hour_h2_2012"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [3, 2]})
    a.fill_between(week.index, week["low"], week["high"], color="#2a6fdb", alpha=0.18, label="80% interval")
    a.plot(week.index, week["actual"], color="#222", lw=1.4, label="actual")
    a.plot(week.index, week["forecast"], color="#2a6fdb", lw=1.6, label="day-ahead forecast")
    a.set_title("Day-ahead forecast vs actual, week of 10 September 2012 (held out)", loc="left", fontsize=11)
    a.set_ylabel("rentals per hour")
    a.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1.0))
    a.spines[["top", "right"]].set_visible(False)
    b.bar(list(by_hour), list(by_hour.values()), color="#9aa5b1")
    b.set_title("Mean absolute error by hour of day, July to December 2012", loc="left", fontsize=11)
    b.set_xlabel("hour")
    b.set_ylabel("MAE (rentals)")
    b.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
