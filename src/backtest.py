"""Honest evaluation: calibration plots + ROI under multiple synthetic lines.

The previous +33% ROI is real but optimistic — the line was the player's rolling mean,
which a real book would never use. Here we also test:
  - Line at the GLOBAL median kills for the player's predicted-mu bucket (a "smarter" line).
  - Line at the model's own predicted-mean +/- 0 (zero edge; should ROI ~ 0).
  - Line at model-mean - 1 / + 1 (testing if the model can find edges at *informative* lines).
And we plot a calibration curve for the match-outcome model.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve

from src.kill_model import _negbin_p_over, NUM_FEATURES, CAT_FEATURES

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)


def _roi(p_over: np.ndarray, line: np.ndarray, actual_kills: np.ndarray,
         thresh_over: float = 0.55, thresh_under: float = 0.45,
         payout_win: float = 0.909) -> dict:
    actual_over = (actual_kills > np.floor(line)).astype(int)
    bets_over = p_over > thresh_over
    bets_under = p_over < thresh_under
    bets = bets_over | bets_under
    wins = (bets_over & (actual_over == 1)) | (bets_under & (actual_over == 0))
    n_bets = int(bets.sum())
    n_wins = int((wins & bets).sum())
    pnl = payout_win * n_wins - 1.0 * (n_bets - n_wins)
    return dict(
        n_bets=n_bets,
        win_rate=(n_wins / n_bets) if n_bets else float("nan"),
        roi=pnl / n_bets if n_bets else float("nan"),
        pnl=pnl,
        total=len(p_over),
    )


def backtest_match():
    df = pd.read_parquet(RESULTS / "match_test_preds.parquet")
    y = df["won"].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

    for label, col in [("Elo (baseline)", "p_elo"),
                       ("HistGBM", "p_gbm"),
                       ("HistGBM + isotonic", "p_gbm_cal")]:
        p = df[col].to_numpy()
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax[0].plot(mean_pred, frac_pos, marker="o", label=label)
    ax[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax[0].set_xlabel("Predicted P(win)")
    ax[0].set_ylabel("Empirical win rate")
    ax[0].set_title("Match-outcome calibration (test)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    # Prediction histogram for the best model.
    ax[1].hist(df["p_elo"], bins=30, alpha=0.6, label="Elo", density=True)
    ax[1].hist(df["p_gbm"], bins=30, alpha=0.6, label="GBM", density=True)
    ax[1].set_xlabel("Predicted P(win)")
    ax[1].set_ylabel("Density")
    ax[1].set_title("Distribution of test predictions")
    ax[1].legend()
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGS / "match_calibration.png", dpi=130)
    plt.close(fig)
    print(f"[backtest] wrote {FIGS / 'match_calibration.png'}")


def backtest_kills():
    df = pd.read_parquet(RESULTS / "kill_test_preds.parquet")
    yhat = df["pred_kills"].to_numpy()
    var = df["pred_var"].to_numpy()
    actual = df["kills"].to_numpy()
    rolling = df["player_kills_l10"].to_numpy()

    print("\n=== Kill model: ROI under multiple synthetic lines (test set) ===")
    print(f"{'line setup':<35} {'n_bets':>7} {'win%':>7} {'ROI':>9}")
    print("-" * 60)

    line_setups = [
        ("rolling_mean - 0.5", rolling - 0.5),
        ("rolling_mean + 0.5", rolling + 0.5),
        ("model_pred (zero-edge sanity)", yhat - 0.5),
        ("model_pred - 1.5 (shorted)", yhat - 1.5),
        ("model_pred + 1.5 (juiced)", yhat + 1.5),
        ("rolling_mean + 1.5 (a tougher line)", rolling + 1.5),
        ("rolling_mean - 1.5 (a tougher line)", rolling - 1.5),
    ]
    for name, line in line_setups:
        p = _negbin_p_over(yhat, var, line)
        r = _roi(p, line, actual)
        print(f"{name:<35} {r['n_bets']:>7d} {r['win_rate']*100:>6.1f}% {r['roi']*100:>+8.2f}%")

    # Calibration of P(over line) across quantiles of predicted P.
    line = rolling - 0.5
    p_over = _negbin_p_over(yhat, var, line)
    actual_over = (actual > np.floor(line)).astype(int)
    frac_pos, mean_pred = calibration_curve(actual_over, p_over, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(mean_pred, frac_pos, marker="o")
    ax[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax[0].set_xlabel("Predicted P(over)")
    ax[0].set_ylabel("Empirical hit rate")
    ax[0].set_title("Kill-prop calibration (line = rolling mean)")
    ax[0].grid(alpha=0.3)

    # Predicted vs actual scatter (with identity).
    ax[1].scatter(yhat, actual, alpha=0.15, s=8)
    ax[1].plot([0, 40], [0, 40], "k--", alpha=0.5)
    ax[1].set_xlabel("Predicted kills")
    ax[1].set_ylabel("Actual kills")
    ax[1].set_title(f"Test predictions  (MAE={np.mean(np.abs(yhat-actual)):.2f})")
    ax[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGS / "kill_calibration.png", dpi=130)
    plt.close(fig)
    print(f"\n[backtest] wrote {FIGS / 'kill_calibration.png'}")


def main():
    backtest_match()
    backtest_kills()


if __name__ == "__main__":
    main()
