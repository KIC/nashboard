<img src="https://frontend-cdn.perplexity.ai/_agi_assets/marketing/hub/brand/logos/2026-10-21/perplexity-horizontal-lockup-offblack.png" style="height:48px;margin-right:32px"/>

# Give me some dense but complete pseudo code for single asset and multivariate. Predicting portfolio variance, dispersion and trend strength in such a way a coding agent would understand what I try to achieve

The specification below is written so a coding agent can build it. It has shared definitions first, then the single-asset version, then the multivariate version, then the evaluation harness. I wrote it from our discussion and didn't run it.

## Shared spec

```text
GOAL
  Differentiable Kalman filter whose noise scales (Q_t, R_t) are set by a small neural net,
  trained end-to-end. Heads on the net forecast (a) variance, (b) dispersion, (c) trend strength.
  Kalman gives a smooth latent trend + slope. Net adapts responsiveness and forecasts risk.

HARD RULES
  R1 CAUSALITY: everything at time t uses data <= t. No smoother, no future-fitted scalers.
     Targets use t+1..t+h but are only used in the loss, never as features.
  R2 Net outputs BOUNDED multiplicative scales on baseline Q0,R0:  s = exp(clip(raw,-2,2)).
  R3 Work in log-prices y_t=log p_t; returns r_t=y_t-y_{t-1}.
  R4 Walk-forward splits with purge gap >= h between train/val/test. Re-fit periodically.
  R5 Numerics: float64 for filter, Joseph-form covariance update, symmetrize P, jitter 1e-9.
  R6 Compare to baselines (below). A learned model that doesn't beat them is not a result.

DEFINITIONS (h = forecast horizon in bars, L = trend smoothing length)
  rv_fwd[t]   = sum_{k=1..h} r[t+k]^2                         (realized variance target)
  z_fwd[t]    = (y[t+h]-y[t]) / sqrt(h * ewma_var[t])          (vol-normalised forward move; clip ±5)
  trend_z[t]  = slope[t|t] * sqrt(L) / sigma_hat[t]            (signed trend strength from filter)
  QLIKE(rv, s2) = rv/s2 - log(rv/s2) - 1
  NIS[t]      = nu[t]' S[t]^-1 nu[t] / dim(nu)                 (should average ~1 if calibrated)
```


## Single asset

```python
# ---------- single asset: local linear trend KF + GRU that sets Q_t, R_t ----------
# state x=[level, slope]; obs y_t = level + noise
F = [[1,1],[0,1]];  H = [[1,0]]
Q0 = diag(q_lvl0, q_slp0)   # init from EM/MLE on train window
R0 = r0                     # init: var of daily returns * 0.5 as rough start
P0 = diag(1.0, 1e-2); x0 = [y[^0], 0]

class Net(nn.Module):
    gru  = GRU(in=D_feat, hid=32)
    h_q  = Linear(32, 3)    # -> raw for [a_lvl, a_slp, beta]
    h_var= Linear(32, 1)    # -> log sigma^2 of next-h return (variance forecast)
    h_tr = Linear(32, 1)    # -> forecast of z_fwd (trend strength, signed)
    h_tp = Linear(32, 1)    # -> logit P(slope sign flips within h)   [optional turning point]

def static_feats(t):        # only data <= t
    return [r[t], abs(r[t]), ewma_vol(r, hl) for hl in (5,20,60), r[t-20:t].mean()/ewma_vol20,
            rolling_skew, rolling_range/ewma_vol20]

def run(y, net, train=True):
    x, P, hid = x0, P0, zeros(32)
    s = [1,1,1]                                   # scales for step 1
    out = []
    for t in 1..T:
        a_lvl,a_slp,beta = s
        Q, R = diag(a_lvl*Q0[0,0], a_slp*Q0[1,1]), beta*R0
        # predict
        x_p = F@x;  P_p = F@P@F.T + Q
        # update with y[t]
        nu = y[t] - H@x_p;  S = H@P_p@H.T + R
        K  = P_p@H.T / S
        x  = x_p + K*nu
        P  = joseph(P_p, K, H, R)
        # filtered quantities
        sigma_hat = sqrt(ewma_var[t])
        trend_z = x[^1]*sqrt(L)/sigma_hat
        # net step: info set = data <= t
        f = concat(static_feats(t), nu/sqrt(S), nu**2/S - 1, trend_z, x[^1]/sqrt(P[1,1]))
        hid = net.gru(f, hid)
        s   = exp(clip(net.h_q(hid), -2, 2))       # scales for step t+1  (R1,R2)
        out[t] = dict(nu=nu, S=S, slope=x[^1], level=x[^0], trend_z=trend_z,
                      logvar=net.h_var(hid), z_hat=net.h_tr(hid), tp_logit=net.h_tp(hid),
                      log_scale=log(s))
    return out

def loss(out, y):
    L_nll   = mean(0.5*(log(S) + nu**2/S))                              # filter likelihood
    L_var   = mean(QLIKE(rv_fwd, exp(logvar)))                          # variance head
    L_trend = 1 - corr(z_hat, z_fwd) + 0.1*huber(z_hat, z_fwd)          # trend head (batch corr)
    L_tp    = bce(tp_logit, flip_label)        # flip_label[t]=1 if sign(slope) changes in (t,t+h] AND |z_fwd|>0.5
    L_smooth= mean(diff(slope)**2) / var(r)                              # smooth line
    L_reg   = mean(log_scale**2)                                         # keep scales near baseline
    return L_nll + 1.0*L_var + 0.5*L_trend + 0.3*L_tp + 0.1*L_smooth + 0.01*L_reg

train: truncated BPTT, windows of 256 bars, stride 64, Adam lr 1e-3, weight decay 1e-4,
       early stop on val QLIKE; clip grad norm 1.0; seeds x5.
```


## Multivariate

```python
# ---------- N assets, K common factors (K=2..3), correlated cross-section ----------
# obs:   y_t (N,) = Lam @ mu_t + s_t + e_t,  e ~ N(0, beta_t * R0)   R0 diag(N)
# state: [mu (K), b (K), s (N)]   dim = 2K+N
#        mu_{t+1}=mu_t+b_t+w1 ; b_{t+1}=b_t+w2 ; s_{t+1}=Phi*s_t+w3   (Phi diag in [0.9,1.0], clamped)
# Lam_t: (N,K) orthonormal, from PCA of returns over rolling window W; refreshed every M bars,
#        sign/order-aligned to previous Lam; treated as constant (no grad) between refreshes. Past data only.
F  = blockdiag([[I_K, I_K],[0, I_K]], diag(Phi))
H_t= [Lam_t, 0_(N,K), I_N]
Qb = blockdiag(diag(q_lvl0*ones(K)), diag(q_slp0*ones(K)), Q_s0)   # baselines (fit by EM on train)
Proj = I - Lam@Lam.T                                                # idiosyncratic shocks orthogonal to factors

def pooled_feats(t):        # permutation-invariant over assets, data <= t
    R_t = r[t]  # (N,)
    return [mean(R_t), std(R_t), quantiles(R_t,[.1,.5,.9]),
            avg_pairwise_corr(r[t-W:t]), ewma_cross_std(r, hl) for hl in (5,20),
            eigvals(corr(r[t-W:t]))[:K], explained_var_ratio(K),
            mean(abs(r[t])) / ewma_mean_abs]

class NetM(nn.Module):
    gru = GRU(in=D, hid=64)
    h_q   = Linear(64, 2K+2)     # raw -> a_lvl[K], a_slp[K], a_idio (scalar), beta (scalar)
    h_fvol= Linear(64, K)        # log factor variances (next-h)
    h_ivol= Linear(64, 1)        # log idio variance multiplier
    h_frho= Linear(64, K*(K-1)//2) # optional factor correlations (tanh) -> Cholesky
    h_disp= Linear(64, 1)        # log cross-sectional dispersion (next-h)
    h_tr  = Linear(64, K)        # forecast of per-factor z_fwd

def run_multi(Y, net):
    x,P,hid = x0,P0,zeros(64); s = ones(2K+2)
    for t in 1..T:
        if t % M == 0: Lam = pca_loadings(r[t-W:t], K, align_to=Lam)        # R1
        Q = Qb.copy(); Q[mu]*=a_lvl; Q[b]*=a_slp; Q[s_block] = a_idio * Proj@Q_s0@Proj.T
        R = beta * R0
        x_p, P_p = F@x, F@P@F.T + Q
        nu = Y[t] - H_t@x_p;  S = H_t@P_p@H_t.T + R               # (N,N); use Cholesky or Woodbury if N>50
        K_g= P_p@H_t.T@inv(S);  x = x_p + K_g@nu;  P = joseph(P_p,K_g,H_t,R)
        sigma_f = sqrt(ewma_var(Lam.T@r[t]))                        # (K,) factor vols
        trend_z = x[b]*sqrt(L)/sigma_f                               # (K,) per-factor trend strength
        f = concat(pooled_feats(t), trend_z, mean(nu**2/diag(S)), nis(nu,S), x[b]/sqrt(diag(P)[b]))
        hid = net.gru(f, hid);  s = exp(clip(net.h_q(hid),-2,2))
        # ---- forecasts issued at t for the next h bars ----
        Sf = Lam@Sigma_f(h_fvol, h_frho)@Lam.T                       # Sigma_f = Dg(L) Corr Dg(L), Corr from Cholesky
        Sigma_hat = Sf + diag(idio_var_base_t * exp(h_ivol))         # (N,N) per-bar covariance forecast
        disp_hat  = exp(net.h_disp(hid))
        out[t] = dict(nu, S, Sigma_hat, disp_hat, z_hat=net.h_tr(hid), trend_z, Lam=Lam,
                      mu=x[mu], slope=x[b], spread=x[s_block])
    return out

def port_var_forecast(Sigma_hat, w, h): return h * (w@Sigma_hat@w)  # w sums to 1 (or any vector)

def loss_multi(out, Y, w_list):
    L_nll   = mean(0.5*(logdet(S) + nu@solve(S,nu)))                                    # filter likelihood
    # covariance calibration: realised h-bar returns vs Sigma_hat
    L_cov   = mean_over_k(0.5*(logdet(Sigma_hat) + r[t+k]@solve(Sigma_hat, r[t+k])))   # k=1..h, use Woodbury
    # portfolio variance for many random weights (forces whole matrix to be right)
    W       = [dirichlet(1,N) for _ in range(32)] + [randn(N)/norm for _ in range(32)] + w_list
    L_pv    = mean(QLIKE(realized_port_var(w,t,h), port_var_forecast(Sigma_hat,w,h)) for w in W)
    # dispersion: target = mean_k std_i(r_i[t+k])  (or std_i of h-bar return)
    L_disp  = mean((log(disp_hat) - log(disp_fwd))**2)
    L_trend = mean over k: 1 - corr(z_hat[:,k], zf_fwd[:,k])      # zf_fwd = factor fwd return / factor vol
    L_smooth= mean(diff(slope,axis=0)**2/var_f);  L_reg = mean(log_scale**2)
    return L_nll + 0.5*L_cov + 1.0*L_pv + 0.5*L_disp + 0.5*L_trend + 0.1*L_smooth + 0.01*L_reg

# derived outputs (no extra training)
port_trend_z[t] = (w@Lam@slope[t]) * sqrt(L) / sqrt(w@Sigma_hat@w)    # portfolio trend strength
spread_z[t]     = spread[t] / std_hist(spread)                         # mean-reversion signal
w_minvar[t]     = solve(Sigma_hat, 1) / (1@solve(Sigma_hat, 1))        # optional: long-only via QP
```


## Evaluation harness

```text
splits: expanding window; train -> val (purged h) -> test; refit every ~63 bars; report each fold.

baselines
  variance:   EWMA(λ=.94 and .97), GARCH(1,1)/GJR, HAR-RV if intraday data exists
  covariance: EWMA cov, rolling PCA-factor cov, Ledoit-Wolf shrinkage
  trend:      plain KF with EM-fit Q,R (static), EMA-slope, 20/60 momentum z
  turning pt: zig-zag labels vs sign flips of baseline slope

metrics (test folds only)
  filter:     mean NIS (~1), innovation autocorr (Ljung-Box), 1-step log-lik
  variance:   QLIKE and MSE on log, Mincer-Zarnowitz R², Diebold-Mariano vs best baseline
  covariance: QLIKE over 1000 random portfolios; realised variance of w_minvar vs baselines
  dispersion: R² on log disp_fwd; corr(disp_hat, disp_fwd)
  trend:      rank IC(z_hat, z_fwd), IC(trend_z, z_fwd), hit-rate by |z| decile, turnover of sign(slope)
  turning pt: precision/recall, detection delay in bars, false flips per 100 bars, AUC of tp_logit
  smoothness: std(diff(slope)) vs tracking RMSE (plot the tradeoff curve)

deliverables: package kf_nn/{data.py, features.py, kalman.py, models.py, losses.py, train.py, eval.py},
              config.yaml (h, L, W, M, K, hl, loss weights), unit tests:
              (a) KF matches filterpy/statsmodels when scales=1,
              (b) shuffling the future leaves outputs at t unchanged (causality test),
              (c) gradients flow to the net through the filter.
```


## Notes for the coding agent

- Start with the net frozen at scale 1. Reproduce the EM-fit Kalman baseline first, then turn on learning.
- Add one loss term at a time and keep a table of out-of-sample metrics per addition.
- The turning-point head is optional. Drop it if its AUC stays near 0.5 out of sample.
- Keep K small and the GRU small. With low signal-to-noise data, overfitting is the main failure mode.

<div align="center">⁂</div>

[^1]: https://portfoliooptimizationbook.com/slides/slides-data-time-series.pdf

