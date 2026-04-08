"""
=============================================================================
Deep Momentum Strategy — Full Pipeline
=============================================================================
Implements the methodology of:
  - Han (2022): "Deep Momentum" (US market, DNN)
  - Han & Qin (2026): "Deep Momentum — International" (XGBoost, Joint Learning)

Core Insight:
  Winner/Loser stock return distributions are bimodal. Classical ML predicts the
  most likely class (mode), ignoring tail risk. Deep Momentum instead estimates
  the full probability distribution over future return deciles, then reclassifies
  stocks by Expected Return (RET) or Sharpe Ratio (SRP) using the law of total
  expectation / variance.

Pipeline:
  1. DataProcessor   — mock panel data + momentum features + cross-sectional z-scores
  2. calculate_bimodality — bimodality metric BM from the papers
  3. DeepMomentumDNN — 5-hidden-layer PyTorch classifier (US model)
  4. XGBoost classifier — multiclass softprob (International model, Joint Learning)
  5. DeepMomentumReclassifier — RET & SRP reclassification
  6. Backtester      — walk-forward backtest, MOM / Naive / RET / SRP strategies

Author : Antigravity (AI) — pair-programmed with user
Date   : 2026-04-08
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, log_loss

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import xgboost as xgb
import yfinance as yf

import matplotlib
matplotlib.use("Agg")            # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


###############################################################################
#  STEP 1 — DataProcessor : Mock Data + Feature Engineering                   #
###############################################################################

class DataProcessor:
    """
    Downloads real stock data from Yahoo Finance (or generates mock data as
    fallback), then engineers 16 features per observation:
      - 5 cross-sectional z-scores of momentum (zMOM_1, zMOM_3, ..., zMOM_12)
      - 5 cross-sectional means  (M_MOM_1, ..., M_MOM_12)
      - 5 cross-sectional stds   (S_MOM_1, ..., S_MOM_12)
      - 1 size-decile dummy      (size_decile in {1, ..., 10})
    Target: future 1-month return r_{t+1}, discretised into cross-sectional
    deciles (class 1 = highest return, class 10 = lowest return).
    """

    MOM_HORIZONS = [1, 3, 6, 9, 12]
    COUNTRIES = ["US", "UK", "JP", "DE", "FR"]

    # -- International ticker universe (20 per country) --
    UNIVERSE = {
        "US": [
            "AAPL", "MSFT", "JPM", "JNJ", "PG", "KO", "PEP", "XOM",
            "CVX", "WMT", "MRK", "PFE", "ABT", "CSCO", "INTC", "IBM",
            "GE", "MMM", "CAT", "BA",
        ],
        "UK": [
            "AZN.L", "SHEL.L", "ULVR.L", "GSK.L", "HSBA.L", "BP.L",
            "RIO.L", "DGE.L", "BARC.L", "LLOY.L", "VOD.L", "BT-A.L",
            "NG.L", "SSE.L", "WPP.L", "STAN.L", "PRU.L", "LGEN.L",
            "ANTO.L", "LAND.L",
        ],
        "JP": [
            "7203.T", "6758.T", "9984.T", "8306.T", "9433.T", "6501.T",
            "4502.T", "8035.T", "7267.T", "6902.T", "7751.T", "4503.T",
            "8316.T", "6301.T", "9432.T", "7974.T", "8411.T", "3382.T",
            "4063.T", "2914.T",
        ],
        "DE": [
            "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "BAS.DE", "BMW.DE",
            "MUV2.DE", "ADS.DE", "HEN3.DE", "BEI.DE", "FRE.DE",
            "EOAN.DE", "RWE.DE", "DB1.DE", "VOW3.DE", "CON.DE",
            "DBK.DE", "DPW.DE", "TKA.DE", "HEI.DE",
        ],
        "FR": [
            "MC.PA", "TTE.PA", "OR.PA", "SAN.PA", "AI.PA", "SU.PA",
            "BNP.PA", "CS.PA", "DG.PA", "RI.PA", "BN.PA", "CAP.PA",
            "SGO.PA", "EN.PA", "GLE.PA", "VIV.PA", "DSY.PA", "ACA.PA",
            "ML.PA", "ORA.PA",
        ],
    }

    def __init__(
        self,
        n_stocks: int = 500,
        n_years: int = 20,
        countries: Optional[List[str]] = None,
        seed: int = SEED,
    ):
        self.n_stocks = n_stocks
        self.n_years = n_years
        self.countries = countries or self.COUNTRIES
        self.seed = seed
        self.panel: Optional[pd.DataFrame] = None
        self.features: Optional[pd.DataFrame] = None

    # --------------------------------------------------------------------- #
    #  1-a  Real data download from Yahoo Finance                            #
    # --------------------------------------------------------------------- #
    def download_real_data(
        self,
        start: str = "2005-01-01",
        end: str = "2024-12-31",
        min_history_months: int = 60,
    ) -> pd.DataFrame:
        """
        Downloads daily price data from Yahoo Finance for the international
        universe (100 tickers across 5 countries), resamples to monthly,
        and builds the panel: date x ticker x country x close x market_cap x volume.

        Market cap is approximated by dollar-volume (close x volume) as a
        cross-sectional size proxy.
        """
        all_tickers = []
        ticker_to_country = {}
        for country, tickers in self.UNIVERSE.items():
            for t in tickers:
                all_tickers.append(t)
                ticker_to_country[t] = country

        print(f"[DataProcessor] Downloading {len(all_tickers)} tickers "
              f"from Yahoo Finance ({start} -> {end}) ...")

        # -- Bulk download (daily) -----------------------------------------
        raw = yf.download(
            all_tickers,
            start=start,
            end=end,
            auto_adjust=True,
            progress=True,
            threads=True,
        )

        # -- Build monthly panel per ticker --------------------------------
        rows = []
        valid_tickers = []
        skipped = []

        for t in all_tickers:
            try:
                # Extract Close and Volume for this ticker
                if isinstance(raw.columns, pd.MultiIndex):
                    close_daily = raw["Close"][t].dropna()
                    vol_daily = raw["Volume"][t].dropna()
                else:
                    # Single ticker edge case
                    close_daily = raw["Close"].dropna()
                    vol_daily = raw["Volume"].dropna()

                # Resample daily -> monthly (last close, total volume)
                monthly_close = close_daily.resample("ME").last().dropna()
                monthly_vol = vol_daily.resample("ME").sum().dropna()

                # Align indices
                common_idx = monthly_close.index.intersection(monthly_vol.index)
                if len(common_idx) < min_history_months:
                    skipped.append((t, len(common_idx)))
                    continue

                for dt in common_idx:
                    rows.append({
                        "date": dt,
                        "ticker": t,
                        "country": ticker_to_country[t],
                        "close": float(monthly_close[dt]),
                        "market_cap": float(monthly_close[dt]) * float(monthly_vol[dt]),
                        "volume": float(monthly_vol[dt]),
                    })
                valid_tickers.append(t)

            except Exception as e:
                skipped.append((t, str(e)))

        self.panel = pd.DataFrame(rows)
        n_tickers = len(valid_tickers)
        n_months = self.panel["date"].nunique()

        print(f"[DataProcessor] Real data loaded: {self.panel.shape[0]:,} rows "
              f"({n_tickers} stocks x {n_months} months)")
        if skipped:
            print(f"  Skipped {len(skipped)} ticker(s): "
                  f"{', '.join(s[0] for s in skipped[:10])}"
                  f"{'...' if len(skipped) > 10 else ''}")

        # Store actual countries present
        self.countries = sorted(self.panel["country"].unique().tolist())
        return self.panel

    # --------------------------------------------------------------------- #
    #  1-b  Mock data generation (fallback)                                  #
    # --------------------------------------------------------------------- #
    def generate_mock_data(self) -> pd.DataFrame:
        """
        Creates a monthly panel: date × ticker × country × close × market_cap × volume.
        Returns are generated from a fat-tailed process (Student-t, df=5) with
        stock-specific drift and volatility to mimic realistic cross-sectional
        dispersion and momentum behaviour.
        """
        rng = np.random.default_rng(self.seed)
        dates = pd.date_range(
            start="2004-01-31", periods=self.n_years * 12, freq="ME"
        )
        n_periods = len(dates)
        stocks_per_country = self.n_stocks // len(self.countries)

        rows = []
        ticker_id = 0
        for country in self.countries:
            for _ in range(stocks_per_country):
                ticker = f"{country}_{ticker_id:04d}"
                ticker_id += 1

                # Stock-specific parameters
                annual_drift = rng.normal(0.06, 0.08)      # ~6 % ± 8 %
                annual_vol = rng.uniform(0.15, 0.55)        # 15–55 %
                monthly_drift = annual_drift / 12
                monthly_vol = annual_vol / np.sqrt(12)

                # Fat-tailed monthly returns (Student-t, df=5)
                raw_returns = rng.standard_t(df=5, size=n_periods) * monthly_vol + monthly_drift

                # --- inject mild momentum autocorrelation (AR(1) with φ ≈ 0.05)
                for t in range(1, n_periods):
                    raw_returns[t] += 0.05 * raw_returns[t - 1]

                # Compute price level from returns
                prices = 100.0 * np.cumprod(1.0 + raw_returns)

                # Market cap & volume (log-normal, loosely correlated with price)
                base_mcap = rng.lognormal(mean=np.log(5e9), sigma=1.2)
                mcaps = base_mcap * (prices / prices[0]) * rng.lognormal(0, 0.05, n_periods)
                volumes = rng.lognormal(mean=np.log(1e6), sigma=0.6, size=n_periods)

                for t in range(n_periods):
                    rows.append(
                        {
                            "date": dates[t],
                            "ticker": ticker,
                            "country": country,
                            "close": prices[t],
                            "market_cap": mcaps[t],
                            "volume": volumes[t],
                        }
                    )

        self.panel = pd.DataFrame(rows)
        print(f"[DataProcessor] Mock panel generated: {self.panel.shape[0]:,} rows "
              f"({self.n_stocks} stocks x {n_periods} months)")
        return self.panel

    # --------------------------------------------------------------------- #
    #  1-b  Feature engineering                                               #
    # --------------------------------------------------------------------- #
    def compute_features(self) -> pd.DataFrame:
        """
        For every (date, ticker) observation, computes:
          • MOM_m  = cumulative return over past m months  (m ∈ {1,3,6,9,12})
          • zMOM_m = cross-sectional z-score of MOM_m
          • M_MOM_m, S_MOM_m = cross-sectional mean / std of MOM_m at date t
          • size_decile = market-cap decile (1=smallest … 10=largest)
          • target_return = r_{t+1}
          • target_class  = cross-sectional decile of r_{t+1}  (1=best … 10=worst)
        """
        if self.panel is None:
            self.generate_mock_data()

        df = self.panel.copy()
        df.sort_values(["ticker", "date"], inplace=True)

        # --- Monthly simple returns
        df["ret"] = df.groupby("ticker")["close"].pct_change()

        # --- Cumulative momentum over m months
        for m in self.MOM_HORIZONS:
            if m == 1:
                df[f"MOM_{m}"] = df.groupby("ticker")["ret"].shift(1)
            else:
                # Rolling product of (1+r) over last m months, then −1
                df[f"MOM_{m}"] = (
                    df.groupby("ticker")["ret"]
                    .shift(1)
                    .transform(lambda s: s.rolling(m).apply(
                        lambda x: np.prod(1 + x) - 1, raw=True
                    ))
                )

        # Drop rows where momentum features are NA (first 12 months per ticker)
        mom_cols = [f"MOM_{m}" for m in self.MOM_HORIZONS]
        df.dropna(subset=mom_cols, inplace=True)

        # --- Cross-sectional statistics per date
        for m in self.MOM_HORIZONS:
            col = f"MOM_{m}"
            grp = df.groupby("date")[col]
            df[f"M_MOM_{m}"] = grp.transform("mean")
            df[f"S_MOM_{m}"] = grp.transform("std")
            df[f"zMOM_{m}"] = (df[col] - df[f"M_MOM_{m}"]) / df[f"S_MOM_{m}"]

        # --- Size decile (1=smallest, 10=largest)
        #     Uses rank-based percentile for robustness with varying sample sizes
        df["size_decile"] = df.groupby("date")["market_cap"].transform(
            lambda x: np.ceil(x.rank(pct=True) * 10).clip(1, 10).astype(int)
        )

        # --- Country dummy (for Joint Learning / XGBoost)
        df["country_code"] = LabelEncoder().fit_transform(df["country"])

        # --- Target: future 1-month return
        df["target_return"] = df.groupby("ticker")["ret"].shift(-1)
        df.dropna(subset=["target_return"], inplace=True)

        # --- Target class: cross-sectional decile of target_return
        #     Class 1 = highest return, Class 10 = lowest return
        #     Uses rank-based percentile for robustness with varying sample sizes
        df["target_class"] = df.groupby("date")["target_return"].transform(
            lambda x: np.ceil(
                x.rank(method="first", ascending=False, pct=True) * 10
            ).clip(1, 10).astype(int)
        )

        # Assemble feature matrix
        feature_cols = (
            [f"zMOM_{m}" for m in self.MOM_HORIZONS]
            + [f"M_MOM_{m}" for m in self.MOM_HORIZONS]
            + [f"S_MOM_{m}" for m in self.MOM_HORIZONS]
            + ["size_decile"]
        )
        keep_cols = (
            ["date", "ticker", "country", "country_code"]
            + feature_cols
            + ["target_return", "target_class"]
        )
        self.features = df[keep_cols].copy().reset_index(drop=True)
        self.feature_cols = feature_cols
        print(f"[DataProcessor] Features computed: {self.features.shape[0]:,} obs x "
              f"{len(feature_cols)} features")
        return self.features


###############################################################################
#  STEP 2 — Bimodality Metric                                                #
###############################################################################

def calculate_bimodality(
    predictions: np.ndarray,
    true_classes: np.ndarray,
    n_classes: int = 10,
) -> float:
    """
    Bimodality measure BM from the Deep Momentum papers.

    Parameters
    ----------
    predictions : array of predicted class labels (1 … 10)
    true_classes : array of actual   class labels (1 … 10)
    n_classes    : number of decile classes (default 10)

    Definitions (using top/bottom 10 % as H/L):
      H predicted = class 1   |   L predicted = class 10
      H actual    = class 1   |   L actual    = class 10

      HH = P(actual=H | pred=H) − 0.1
      HL = P(actual=L | pred=H) − 0.1
      LL = P(actual=L | pred=L) − 0.1
      LH = P(actual=H | pred=L) − 0.1

    BM = −[(HH − HL) + (LL − LH)] / 2
      Positive BM → bimodal distribution (momentum reversals are frequent).
    """
    pred_H_mask = predictions == 1       # predicted Winners (top decile)
    pred_L_mask = predictions == n_classes  # predicted Losers  (bottom decile)
    true_H_mask = true_classes == 1
    true_L_mask = true_classes == n_classes

    n_pred_H = pred_H_mask.sum()
    n_pred_L = pred_L_mask.sum()
    baseline = 1.0 / n_classes            # 0.1 for 10 classes

    if n_pred_H == 0 or n_pred_L == 0:
        return 0.0

    HH = (pred_H_mask & true_H_mask).sum() / n_pred_H - baseline
    HL = (pred_H_mask & true_L_mask).sum() / n_pred_H - baseline
    LL = (pred_L_mask & true_L_mask).sum() / n_pred_L - baseline
    LH = (pred_L_mask & true_H_mask).sum() / n_pred_L - baseline

    BM = -((HH - HL) + (LL - LH)) / 2.0
    return BM


###############################################################################
#  STEP 3-A — Deep Neural Network (PyTorch) — US Model                       #
###############################################################################

class _DNNModule(nn.Module):
    """5 hidden layers × 64 neurons, ReLU, Softmax output (10 classes)."""

    def __init__(self, input_dim: int, n_classes: int = 10, hidden: int = 64):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(5):
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.BatchNorm1d(hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            in_dim = hidden
        layers.append(nn.Linear(hidden, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # raw logits — CrossEntropyLoss applies softmax


class DeepMomentumDNN:
    """
    Wrapper around the PyTorch DNN for 10-class probability prediction.
    Trains with Cross-Entropy, Adam, and Early Stopping on a validation split.
    """

    def __init__(
        self,
        input_dim: int,
        n_classes: int = 10,
        hidden: int = 64,
        lr: float = 1e-3,
        batch_size: int = 512,
        max_epochs: int = 100,
        patience: int = 10,
        device: Optional[str] = None,
    ):
        self.n_classes = n_classes
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _DNNModule(input_dim, n_classes, hidden).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        self.criterion = nn.CrossEntropyLoss()

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = False,
    ):
        """Train with optional early stopping on validation loss."""
        # If no validation set provided, carve 15 % from training data
        if X_val is None:
            n = len(X_train)
            idx = np.random.permutation(n)
            split = int(0.85 * n)
            X_val, y_val = X_train[idx[split:]], y_train[idx[split:]]
            X_train, y_train = X_train[idx[:split]], y_train[idx[:split]]

        # Classes must be 0-indexed for PyTorch
        y_train_0 = y_train - 1
        y_val_0 = y_val - 1

        train_ds = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train_0, dtype=torch.long),
        )
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        X_val_t = torch.tensor(X_val, dtype=torch.float32).to(self.device)
        y_val_t = torch.tensor(y_val_0, dtype=torch.long).to(self.device)

        best_val_loss = np.inf
        epochs_no_improve = 0
        best_state = None

        for epoch in range(1, self.max_epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            for xb, yb in train_dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(xb)
                loss = self.criterion(logits, yb)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item() * len(xb)

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(X_val_t)
                val_loss = self.criterion(val_logits, y_val_t).item()

            if verbose and epoch % 20 == 0:
                print(f"  [DNN] Epoch {epoch:3d}  train_loss={epoch_loss/len(X_train):.4f}  "
                      f"val_loss={val_loss:.4f}")

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                epochs_no_improve = 0
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    if verbose:
                        print(f"  [DNN] Early stopping at epoch {epoch}")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns (n_samples, n_classes) probability matrix."""
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model(X_t)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns predicted class labels (1-indexed)."""
        probs = self.predict_proba(X)
        return probs.argmax(axis=1) + 1


###############################################################################
#  STEP 3-B — XGBoost Multiclass — International Model (Joint Learning)      #
###############################################################################

class DeepMomentumXGB:
    """
    XGBClassifier with objective='multi:softprob'.
    Joint Learning = train on all countries at once, with country_code as a
    categorical feature.
    """

    def __init__(
        self,
        n_classes: int = 10,
        n_estimators: int = 150,
        max_depth: int = 5,
        learning_rate: float = 0.08,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        early_stopping_rounds: int = 15,
        seed: int = SEED,
    ):
        self.n_classes = n_classes
        self.early_stopping_rounds = early_stopping_rounds
        self.model = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            tree_method="hist",
            random_state=seed,
            verbosity=0,
            eval_metric="mlogloss",
            early_stopping_rounds=early_stopping_rounds,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        verbose: bool = False,
    ):
        # XGBoost expects 0-indexed labels
        y_train_0 = y_train - 1
        if X_val is None:
            n = len(X_train)
            idx = np.random.permutation(n)
            split = int(0.85 * n)
            X_val, y_val = X_train[idx[split:]], y_train[idx[split:]]
            X_train, y_train = X_train[idx[:split]], y_train[idx[:split]]
            y_train_0 = y_train - 1

        y_val_0 = y_val - 1
        self.model.fit(
            X_train, y_train_0,
            eval_set=[(X_val, y_val_0)],
            verbose=verbose,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X).astype(int) + 1


###############################################################################
#  STEP 4 — DeepMomentumReclassifier (RET & SRP)                            #
###############################################################################

class DeepMomentumReclassifier:
    """
    Given a trained model's class probability outputs, reclassify each stock
    by its Expected Return (RET) or Sharpe-Ratio Proxy (SRP).

    For each class k ∈ {1,…,10}, we compute from training data:
        μ_k  = mean historical return of class k
        σ²_k = variance of historical return of class k

    Then for each test stock i with predicted probability vector ŷ_i:
        RET_i  = Σ_k  ŷ_{i,k} · μ_k              (law of total expectation)
        Var_i  = Σ_k  ŷ_{i,k}·(σ²_k + μ²_k) − RET_i²  (law of total variance)
        SRP_i  = RET_i / √Var_i
    """

    def __init__(self):
        self.class_means: Optional[np.ndarray] = None    # (10,)
        self.class_vars: Optional[np.ndarray] = None     # (10,)

    def fit(self, y_true_classes: np.ndarray, y_true_returns: np.ndarray):
        """
        Compute historical class-level return statistics from training data.
        y_true_classes: 1-indexed class labels
        y_true_returns: actual realized returns
        """
        n_classes = 10
        self.class_means = np.zeros(n_classes)
        self.class_vars = np.zeros(n_classes)
        for k in range(1, n_classes + 1):
            mask = y_true_classes == k
            if mask.sum() > 1:
                rets_k = y_true_returns[mask]
                self.class_means[k - 1] = rets_k.mean()
                self.class_vars[k - 1] = rets_k.var()
            else:
                self.class_means[k - 1] = 0.0
                self.class_vars[k - 1] = 1e-8

    def reclassify(
        self, proba: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        proba : (n_samples, 10) — predicted class probabilities

        Returns
        -------
        ret_scores : expected return per stock  (RET_i)
        srp_scores : Sharpe-ratio proxy per stock (SRP_i)
        """
        mu = self.class_means                      # (10,)
        sigma2 = self.class_vars                   # (10,)

        # Law of total expectation
        ret_scores = proba @ mu                     # (n,)

        # Law of total variance
        var_scores = proba @ (sigma2 + mu ** 2) - ret_scores ** 2
        var_scores = np.maximum(var_scores, 1e-12)  # numerical guard
        srp_scores = ret_scores / np.sqrt(var_scores)

        return ret_scores, srp_scores


###############################################################################
#  STEP 5 — Backtester (Walk-Forward)                                        #
###############################################################################

class Backtester:
    """
    Walk-forward backtest with expanding or rolling training window.

    Strategies:
      1. MOM        — classical momentum: long top 10 % past 12-m return,
                      short bottom 10 %.
      2. XGB-Naive  — long predicted class 1, short predicted class 10.
      3. RET        — long top 10 % by expected return, short bottom 10 %.
      4. SRP        — long top 10 % by Sharpe-ratio proxy, short bottom 10 %.

    Portfolios are equal-weighted, rebalanced monthly, and market-neutral
    (dollar-neutral long/short).
    """

    def __init__(
        self,
        data: pd.DataFrame,
        feature_cols: List[str],
        model_type: str = "xgb",           # "dnn" or "xgb"
        train_window_months: int = 120,     # 10 years
        min_train_months: int = 60,         # 5 years minimum
        expanding: bool = True,
        rebal_freq: int = 3,               # rebalance every N months
    ):
        self.data = data.copy()
        self.feature_cols = feature_cols
        self.model_type = model_type
        self.train_window = train_window_months
        self.min_train = min_train_months
        self.expanding = expanding
        self.rebal_freq = rebal_freq
        self.dates = sorted(self.data["date"].unique())

    # ------------------------------------------------------------------ #
    def _build_model(self, input_dim: int):
        """Factory for the appropriate model."""
        if self.model_type == "dnn":
            return DeepMomentumDNN(input_dim=input_dim)
        return DeepMomentumXGB()

    # ------------------------------------------------------------------ #
    def run(self, verbose: bool = True) -> pd.DataFrame:
        """
        Execute the full walk-forward backtest.
        Returns a DataFrame with monthly strategy returns.
        """
        results = []
        reclassifier = DeepMomentumReclassifier()
        dates = self.dates

        # Include country_code in features for Joint Learning (XGBoost)
        feat_cols = self.feature_cols.copy()
        if self.model_type == "xgb" and "country_code" not in feat_cols:
            feat_cols.append("country_code")

        input_dim = len(feat_cols)
        rebal_counter = 0

        for t_idx in range(self.min_train, len(dates) - 1):
            rebal_counter += 1
            if rebal_counter % self.rebal_freq != 1 and self.rebal_freq > 1:
                continue
            test_date = dates[t_idx]
            if self.expanding:
                train_start = dates[0]
            else:
                start_idx = max(0, t_idx - self.train_window)
                train_start = dates[start_idx]
            train_end = dates[t_idx - 1]

            # Split data
            train_mask = (self.data["date"] >= train_start) & (
                self.data["date"] <= train_end
            )
            test_mask = self.data["date"] == test_date

            df_train = self.data[train_mask]
            df_test = self.data[test_mask]

            if len(df_test) < 20:
                continue

            X_train = df_train[feat_cols].values.astype(np.float32)
            y_train = df_train["target_class"].values.astype(int)
            r_train = df_train["target_return"].values

            X_test = df_test[feat_cols].values.astype(np.float32)
            y_test = df_test["target_class"].values.astype(int)
            r_test = df_test["target_return"].values

            # --- Train model
            model = self._build_model(input_dim)
            model.fit(X_train, y_train, verbose=False)

            # --- Predict probabilities
            proba = model.predict_proba(X_test)            # (n, 10)
            pred_class = proba.argmax(axis=1) + 1           # 1-indexed

            # --- Reclassification
            reclassifier.fit(y_train, r_train)
            ret_scores, srp_scores = reclassifier.reclassify(proba)

            # --- Bimodality
            bm = calculate_bimodality(pred_class, y_test)

            # --- Build strategy returns for this month
            n_test = len(r_test)
            top_k = max(1, n_test // 10)

            # 1. MOM: sort by past 12-month momentum
            mom_col_idx = feat_cols.index("zMOM_12") if "zMOM_12" in feat_cols else 0
            mom_scores = X_test[:, mom_col_idx]
            mom_rank = mom_scores.argsort()[::-1]
            mom_long = mom_rank[:top_k]
            mom_short = mom_rank[-top_k:]
            ret_mom = r_test[mom_long].mean() - r_test[mom_short].mean()

            # 2. Naive: long class 1, short class 10
            naive_long = np.where(pred_class == 1)[0]
            naive_short = np.where(pred_class == 10)[0]
            if len(naive_long) == 0:
                naive_long = proba[:, 0].argsort()[-top_k:]
            if len(naive_short) == 0:
                naive_short = proba[:, 9].argsort()[-top_k:]
            ret_naive = r_test[naive_long].mean() - r_test[naive_short].mean()

            # 3. RET: sort by expected return
            ret_rank = ret_scores.argsort()[::-1]
            ret_long = ret_rank[:top_k]
            ret_short = ret_rank[-top_k:]
            ret_ret = r_test[ret_long].mean() - r_test[ret_short].mean()

            # 4. SRP: sort by Sharpe-ratio proxy
            srp_rank = srp_scores.argsort()[::-1]
            srp_long = srp_rank[:top_k]
            srp_short = srp_rank[-top_k:]
            ret_srp = r_test[srp_long].mean() - r_test[srp_short].mean()

            # 5. Market return (equal-weight)
            ret_mkt = r_test.mean()

            results.append(
                {
                    "date": test_date,
                    "MOM": ret_mom,
                    "Naive_ML": ret_naive,
                    "RET": ret_ret,
                    "SRP": ret_srp,
                    "Market": ret_mkt,
                    "BM": bm,
                    "n_stocks": n_test,
                }
            )

            if verbose and (t_idx - self.min_train) % 12 == 0:
                print(
                    f"  [{test_date.strftime('%Y-%m')}]  MOM={ret_mom:+.4f}  "
                    f"Naive={ret_naive:+.4f}  RET={ret_ret:+.4f}  "
                    f"SRP={ret_srp:+.4f}  BM={bm:+.3f}"
                )

        self.results = pd.DataFrame(results).set_index("date")
        return self.results

    # ------------------------------------------------------------------ #
    #  Performance analytics                                              #
    # ------------------------------------------------------------------ #
    @staticmethod
    def compute_metrics(returns: pd.Series, rf: float = 0.0) -> Dict:
        """Annualised performance metrics for a monthly return series."""
        n = len(returns)
        if n < 2:
            return {}
        ann_ret = (1 + returns).prod() ** (12 / n) - 1
        ann_vol = returns.std() * np.sqrt(12)
        sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else 0.0
        cum = (1 + returns).cumprod()
        drawdown = cum / cum.cummax() - 1
        max_dd = drawdown.min()
        return {
            "Ann. Return": ann_ret,
            "Ann. Volatility": ann_vol,
            "Sharpe Ratio": sharpe,
            "Max Drawdown": max_dd,
            "Cumulative Return": cum.iloc[-1] - 1,
        }

    def summary(self) -> pd.DataFrame:
        """Summary table comparing all strategies."""
        strategies = ["MOM", "Naive_ML", "RET", "SRP"]
        rows = {}
        for s in strategies:
            rows[s] = self.compute_metrics(self.results[s])
            # Alpha vs market
            excess = self.results[s] - self.results["Market"]
            alpha_ann = (1 + excess).prod() ** (12 / len(excess)) - 1
            rows[s]["Alpha vs Mkt"] = alpha_ann
        df = pd.DataFrame(rows).T
        return df

    # ------------------------------------------------------------------ #
    #  Plotting                                                           #
    # ------------------------------------------------------------------ #
    def plot(self, save_path: str = "deep_momentum_backtest.png"):
        """Equity curves + metrics table."""
        fig, axes = plt.subplots(2, 1, figsize=(14, 10),
                                 gridspec_kw={"height_ratios": [3, 1]})
        fig.suptitle("Deep Momentum Backtest — Strategy Comparison",
                     fontsize=16, fontweight="bold", y=0.97)

        # --- Equity curves
        ax = axes[0]
        strategies = ["MOM", "Naive_ML", "RET", "SRP"]
        colours = {"MOM": "#7f8c8d", "Naive_ML": "#e67e22",
                   "RET": "#2ecc71", "SRP": "#3498db"}
        for s in strategies:
            cum = (1 + self.results[s]).cumprod()
            ax.plot(cum.index, cum.values, label=s, color=colours[s], linewidth=1.5)
        ax.set_ylabel("Cumulative Return (Growth of $1)")
        ax.legend(loc="upper left", frameon=True)
        ax.grid(True, alpha=0.3)
        ax.set_title("Equity Curves (Long/Short, Equal-Weighted)", fontsize=12)

        # --- Metrics table
        ax2 = axes[1]
        ax2.axis("off")
        summary = self.summary()
        cell_text = []
        for idx, row in summary.iterrows():
            cell_text.append([
                f"{row['Ann. Return']:.2%}",
                f"{row['Ann. Volatility']:.2%}",
                f"{row['Sharpe Ratio']:.2f}",
                f"{row['Max Drawdown']:.2%}",
                f"{row['Alpha vs Mkt']:.2%}",
            ])
        table = ax2.table(
            cellText=cell_text,
            rowLabels=summary.index.tolist(),
            colLabels=["Ann. Ret", "Ann. Vol", "Sharpe", "Max DD", "Alpha"],
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.6)
        # Style header
        for (row_idx, col_idx), cell in table.get_celld().items():
            if row_idx == 0:
                cell.set_facecolor("#2c3e50")
                cell.set_text_props(color="white", fontweight="bold")
            elif col_idx == -1:
                cell.set_facecolor("#ecf0f1")
                cell.set_text_props(fontweight="bold")

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[Backtester] Chart saved -> {save_path}")


###############################################################################
#  MAIN — End-to-End Simulation                                              #
###############################################################################

if __name__ == "__main__":

    # -- 1. Generate data & features ------------------------------------
    print("=" * 72)
    print(" DEEP MOMENTUM -- Full Pipeline (Real Data via Yahoo Finance)")
    print("=" * 72)

    processor = DataProcessor()

    # -- Download real data from Yahoo Finance --------------------------
    panel = processor.download_real_data(
        start="2005-01-01",
        end="2024-12-31",
        min_history_months=60,
    )
    features = processor.compute_features()

    print(f"\nSample features:\n{features.head()}")
    print(f"\nTarget class distribution:\n{features['target_class'].value_counts().sort_index()}")
    print(f"Countries: {sorted(features['country'].unique())}")
    print(f"Date range: {features['date'].min().strftime('%Y-%m')} -> "
          f"{features['date'].max().strftime('%Y-%m')}")

    # -- 2. Bimodality check on raw momentum ----------------------------
    print("\n" + "-" * 72)
    print(" Bimodality analysis on classical momentum classification")
    print("-" * 72)

    # Simple momentum classifier: predict top/bottom decile by zMOM_12
    for date in sorted(features["date"].unique())[-3:]:
        df_t = features[features["date"] == date]
        if len(df_t) < 20:
            continue
        mom = df_t["zMOM_12"].values
        n_bins = min(10, len(df_t) // 2)
        pred = pd.qcut(
            pd.Series(-mom).rank(method="first"), n_bins,
            labels=False, duplicates="drop"
        ).values + 1
        true = df_t["target_class"].values
        bm = calculate_bimodality(pred, true, n_classes=n_bins)
        print(f"  {date.strftime('%Y-%m')}  BM = {bm:+.4f}  (n={len(df_t)})")

    # -- 3. Walk-forward backtest with XGBoost (International model) ----
    print("\n" + "-" * 72)
    print(" Walk-forward backtest : XGBoost (Joint Learning, all countries)")
    print("-" * 72)

    bt_xgb = Backtester(
        data=features,
        feature_cols=processor.feature_cols,
        model_type="xgb",
        expanding=False,
        train_window_months=60,
        min_train_months=36,
        rebal_freq=3,
    )
    results_xgb = bt_xgb.run(verbose=True)

    print("\n" + "=" * 72)
    print(" XGBoost Strategy Comparison")
    print("=" * 72)
    summary_xgb = bt_xgb.summary()
    print(summary_xgb.to_string(float_format=lambda x: f"{x:.4f}"))
    bt_xgb.plot(save_path=r"deep_momentum_xgb_backtest.png")

    # -- 4. Walk-forward backtest with DNN (US model) -------------------
    #    DNN on US-only data (Paper 1 methodology)
    print("\n" + "-" * 72)
    print(" Walk-forward backtest : DNN (US only)")
    print("-" * 72)

    features_us = features[features["country"] == "US"].copy()
    print(f"  US stocks: {features_us['ticker'].nunique()} tickers, "
          f"{features_us.shape[0]:,} obs")

    bt_dnn = Backtester(
        data=features_us,
        feature_cols=processor.feature_cols,
        model_type="dnn",
        expanding=False,
        train_window_months=60,
        min_train_months=36,
        rebal_freq=3,
    )
    results_dnn = bt_dnn.run(verbose=True)

    print("\n" + "=" * 72)
    print(" DNN (US) Strategy Comparison")
    print("=" * 72)
    summary_dnn = bt_dnn.summary()
    print(summary_dnn.to_string(float_format=lambda x: f"{x:.4f}"))
    bt_dnn.plot(save_path=r"deep_momentum_dnn_backtest.png")

    # -- 5. Average bimodality over the test period ---------------------
    print("\n" + "-" * 72)
    print(" Average Bimodality (BM) over test period")
    print("-" * 72)
    print(f"  XGBoost (International) : {results_xgb['BM'].mean():+.4f}")
    print(f"  DNN (US)                : {results_dnn['BM'].mean():+.4f}")

    # -- Save detailed results to CSV -----------------------------------
    results_xgb.to_csv("deep_momentum_xgb_returns.csv")
    results_dnn.to_csv("deep_momentum_dnn_returns.csv")
    summary_xgb.to_csv("deep_momentum_xgb_summary.csv")
    summary_dnn.to_csv("deep_momentum_dnn_summary.csv")

    print("\n" + "=" * 72)
    print(" Pipeline complete. Charts + CSV saved.")
    print("=" * 72)
