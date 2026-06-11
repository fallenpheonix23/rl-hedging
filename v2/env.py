"""OptionHedgingEnv: gymnasium environment for hedging a short portfolio of
European calls on a GBM underlying calibrated to SPY.

Conventions
-----------
- The agent is SHORT 3 European calls (1 unit each, equal weight).
  Option P&L per step is therefore -(change in sum of BS prices).
- Portfolio net delta/gamma are the *position* greeks, i.e. -sum(per-option
  greek). A delta hedger holds hedge_position = -net_delta = +sum(delta_i),
  which lies in [0, 3] and fits the position clip of [-3, 3].
- One timestep = one trading day (dt = 1/252).
- delta_pnl includes the self-financing cash account (short premium minus
  stock funding, earning r), so a perfect delta hedge has zero expected P&L
  under the risk-neutral GBM drift.
- At episode end (minimum expiry across the 3 options) the expiring option(s)
  are marked at intrinsic payoff and the remaining options at their BS
  liquidation value, so the terminal mark-to-market already books the final
  option payoffs. The hedge is closed with transaction cost applied.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.stats import norm

TRADING_DAYS = 252


class OptionHedgingEnv(gym.Env):
    metadata = {"render_modes": ["history"]}

    def __init__(
        self,
        risk_aversion: float = 0.5,
        sigma: float = 0.18,
        r: float = 0.05,
        s0_low: float = 400.0,
        s0_high: float = 500.0,
        strike_low: float = 0.85,
        strike_high: float = 1.15,
        expiry_low: int = 21,
        expiry_high: int = 63,
        n_options: int = 3,
        cost_bps: float = 5.0,       # one-way cost, bps of traded notional
        max_trade: float = 2.0,      # action bound
        max_position: float = 3.0,   # total hedge position clip
        vol_window: int = 20,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.risk_aversion = risk_aversion
        self.sigma = sigma
        self.r = r
        self.s0_low, self.s0_high = s0_low, s0_high
        self.strike_low, self.strike_high = strike_low, strike_high
        self.expiry_low, self.expiry_high = expiry_low, expiry_high
        self.n_options = n_options
        self.cost_bps = cost_bps
        self.cost_rate = cost_bps / 10_000.0  # v2: 5 bps == 0.0005, unchanged
        self.max_trade = max_trade
        self.max_position = max_position
        self.vol_window = vol_window
        self.dt = 1.0 / TRADING_DAYS
        self.render_mode = render_mode

        self.obs_dim = 5 * n_options + 4  # 19 for n_options=3
        self.action_space = spaces.Box(
            low=-max_trade, high=max_trade, shape=(1,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )

    # ------------------------------------------------------------------ #
    # Black-Scholes
    # ------------------------------------------------------------------ #
    @staticmethod
    def _compute_bs_greeks(S, K, T, r, sigma):
        """European call price, delta, gamma, vega (per 1.0 of vol).

        Handles T <= 0 by returning intrinsic value and limiting greeks.
        """
        if T <= 0:
            price = max(S - K, 0.0)
            delta = 1.0 if S > K else 0.0
            return price, delta, 0.0, 0.0
        sqrtT = np.sqrt(T)
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrtT)
        d2 = d1 - sigma * sqrtT
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
        gamma = norm.pdf(d1) / (S * sigma * sqrtT)
        vega = S * norm.pdf(d1) * sqrtT
        return price, delta, gamma, vega

    # ------------------------------------------------------------------ #
    # GBM dynamics
    # ------------------------------------------------------------------ #
    def _simulate_gbm_step(self, S):
        z = self.np_random.standard_normal()
        log_ret = (self.r - 0.5 * self.sigma**2) * self.dt + self.sigma * np.sqrt(self.dt) * z
        return S * np.exp(log_ret), log_ret

    # ------------------------------------------------------------------ #
    # State helpers
    # ------------------------------------------------------------------ #
    def _option_values(self):
        """Per-option (price, delta, gamma, vega) at current S and days left."""
        out = []
        for K, days in zip(self.strikes, self.days_left):
            T = max(days, 0) * self.dt
            out.append(self._compute_bs_greeks(self.S, K, T, self.r, self.sigma))
        return out

    def _realised_vol(self):
        rets = np.asarray(self.log_returns[-self.vol_window:])
        return float(np.std(rets, ddof=1) * np.sqrt(TRADING_DAYS))

    def _get_obs(self):
        feats = []
        net_delta = 0.0
        net_gamma = 0.0
        for (price, delta, gamma, vega), K, days in zip(
            self._option_values(), self.strikes, self.days_left
        ):
            T = max(days, 0) * self.dt
            feats.extend([
                delta,                  # [0, 1]
                gamma * self.S / 10.0,  # dollar-gamma scale, O(1)
                vega / self.S,          # O(0.1)
                T,                      # years, O(0.1)
                self.S / K,             # moneyness, O(1)
            ])
            net_delta += -delta         # short position greeks
            net_gamma += -gamma
        feats.extend([
            self._realised_vol(),                 # O(0.2)
            self.hedge_pos / self.max_position,   # [-1, 1]
            net_delta / self.n_options,           # [-1, 0]
            net_gamma * self.S / 10.0,            # O(1)
        ])
        return np.asarray(feats, dtype=np.float32)

    @property
    def portfolio_net_delta(self):
        """Position net delta of the short option book (units of underlying)."""
        return -sum(v[1] for v in self._option_values())

    # ------------------------------------------------------------------ #
    # Gymnasium API
    # ------------------------------------------------------------------ #
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.S = float(self.np_random.uniform(self.s0_low, self.s0_high))
        self.strikes = self.np_random.uniform(
            self.strike_low * self.S, self.strike_high * self.S, size=self.n_options
        )
        self.expiries = self.np_random.integers(
            self.expiry_low, self.expiry_high + 1, size=self.n_options
        )
        self.days_left = self.expiries.astype(int).copy()
        self.episode_len = int(self.days_left.min())
        self.t = 0
        self.hedge_pos = 0.0

        # Burn-in returns so the 20-day realised vol is defined from step 0.
        self.log_returns = []
        s = self.S
        for _ in range(self.vol_window):
            s, lr = self._simulate_gbm_step(s)
            self.log_returns.append(lr)

        self.prev_option_value = sum(v[0] for v in self._option_values())
        self.history = {
            "S": [self.S],
            "hedge_pos": [self.hedge_pos],
            "net_delta": [self.portfolio_net_delta],
            "delta_pnl": [],
            "transaction_cost": [],
            "reward": [],
            "action": [],
            "strikes": self.strikes.copy(),
            "expiries": self.expiries.copy(),
        }
        return self._get_obs(), {}

    def step(self, action):
        a = float(np.clip(np.asarray(action).reshape(-1)[0], -self.max_trade, self.max_trade))
        new_pos = float(np.clip(self.hedge_pos + a, -self.max_position, self.max_position))
        trade = new_pos - self.hedge_pos
        cost = self.cost_rate * abs(trade) * self.S
        self.hedge_pos = new_pos

        prev_S = self.S
        self.S, log_ret = self._simulate_gbm_step(self.S)
        self.log_returns.append(log_ret)
        self.t += 1
        self.days_left -= 1

        option_value = sum(v[0] for v in self._option_values())
        option_pnl = -(option_value - self.prev_option_value)  # short book
        hedge_pnl = self.hedge_pos * (self.S - prev_S)
        # Self-financing cash account: premium received minus stock funding
        # earns the risk-free rate. Without this the delta-hedged book drifts
        # by r*(delta*S - C)*dt per step and terminal hedging error is biased.
        financing = self.r * (self.prev_option_value - self.hedge_pos * prev_S) * self.dt
        delta_pnl = option_pnl + hedge_pnl + financing
        self.prev_option_value = option_value

        terminated = self.t >= self.episode_len
        if terminated:
            # Close the hedge at the final price, with transaction cost.
            cost += self.cost_rate * abs(self.hedge_pos) * self.S
            self.hedge_pos = 0.0

        reward = delta_pnl - cost - self.risk_aversion * delta_pnl**2

        self.history["S"].append(self.S)
        self.history["hedge_pos"].append(self.hedge_pos)
        self.history["net_delta"].append(self.portfolio_net_delta)
        self.history["delta_pnl"].append(delta_pnl)
        self.history["transaction_cost"].append(cost)
        self.history["reward"].append(reward)
        self.history["action"].append(a)

        info = {
            "delta_pnl": delta_pnl,
            "transaction_cost": cost,
            "hedge_pos": self.hedge_pos,
            "S": self.S,
            "net_delta": self.portfolio_net_delta,
        }
        return self._get_obs(), float(reward), terminated, False, info

    def render(self):
        """Return the recorded episode history for later plotting."""
        return self.history
