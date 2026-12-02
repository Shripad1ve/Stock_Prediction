"""Run the whole pipeline:  python src/main.py"""
import matplotlib
matplotlib.use("Agg")            # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from backtest import metrics, run_backtest
from config import OUT_DIR, TICKER
from data_loader import load_prices
from features import FEATURE_COLS, build_features
from models import compare_models, fit_models, time_split


def main():
    OUT_DIR.mkdir(exist_ok=True)
    prices, source = load_prices()
    print(f"Data source: {source} | rows: {len(prices)} | {prices.index[0].date()} -> {prices.index[-1].date()}")

    data = build_features(prices)
    train, test = time_split(data)
    print(f"Train: {len(train)} rows | Test: {len(test)} rows")

    lin_s, rf_s = fit_models(train)
    print("Best Ridge params:", lin_s.best_params_)
    print("Best RF params   :", rf_s.best_params_)

    table, preds = compare_models(train, test, lin_s, rf_s)
    print("\n=== Test-set performance ===")
    print(table.round(5).to_string())
    table.to_csv(OUT_DIR / "model_comparison.csv")

    # ---- backtest the better model by RMSE ----
    best = table.drop(index=table.index[0])["RMSE"].idxmin()
    bt = run_backtest(test, preds[best])
    summary = pd.DataFrame(
        {"Strategy (" + best + ")": metrics(bt["strategy"]), "Buy & Hold": metrics(bt["buy_hold"])}
    )
    print("\n=== Backtest (with transaction costs) ===")
    print(summary.round(4).to_string())
    summary.to_csv(OUT_DIR / "backtest_summary.csv")

    # ---- plots ----
    fig, ax = plt.subplots(3, 1, figsize=(11, 12))
    prices["Close"].plot(ax=ax[0], title=f"{TICKER} close price ({source})")
    sma20, sma50 = prices["Close"].rolling(20).mean(), prices["Close"].rolling(50).mean()
    sma20.plot(ax=ax[0], label="SMA20"); sma50.plot(ax=ax[0], label="SMA50"); ax[0].legend()

    rf = rf_s.best_estimator_
    imp = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values()
    imp.plot.barh(ax=ax[1], title="Random Forest feature importance")

    (1 + bt[["strategy", "buy_hold"]]).cumprod().plot(ax=ax[2], title="Test-period equity curve (growth of 1)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "dashboard.png", dpi=130)
    print(f"\nSaved plots + CSVs to {OUT_DIR}")


if __name__ == "__main__":
    main()
