# Separating Process Noise from Observation Error: Stochastic SDE PSMs
Simon Frost
2026-12-13

- [Overview](#overview)
- [Setup](#setup)
- [Simulating a Stochastic Population Process with Missing
  Observations](#simulating-a-stochastic-population-process-with-missing-observations)
- [Fitting with Continuous-Discrete EKF + Laplace
  Smoothing](#fitting-with-continuous-discrete-ekf--laplace-smoothing)
- [Comparing Latent State Recovery vs Deterministic ODE
  Fit](#comparing-latent-state-recovery-vs-deterministic-ode-fit)
- [Summary](#summary)

## Overview

Ecological time series are buffeted by two fundamentally distinct
sources of randomness: **process noise** (environmental/demographic
stochasticity that perturbs the population trajectory and propagates
forward in time) and **observation error** (measurement noise that
corrupts a census without altering the underlying population). Fitting a
deterministic ODE to a process-noise trajectory attributes persistent
stochastic excursions to the unknown drift function, producing
overfitted or biased functional responses.

`PartiallySpecifiedModels.jl` v0.3 introduces `SDEPSMProblem` and
`EKFSolver` — a continuous-discrete Extended Kalman Filter (CD-EKF) with
Rauch–Tung–Striebel (RTS) state smoothing and outer
Laplace/Fellner–Schall smoothing selection — to jointly separate process
noise, observation error, latent states (even across missing `NaN`
censuses), and unknown drift curves.

## Setup

``` julia
using PartiallySpecifiedModels
using PartiallySpecifiedModels: solve
using Random
using Statistics
using Printf
```

## Simulating a Stochastic Population Process with Missing Observations

We simulate a continuous-time stochastic population governed by a
nonlinear density-dependent drift $f(N)$ plus environmental process
noise $\sigma_{\text{proc}}\,dW_t$, observed with measurement noise
$\sigma_{\text{obs}} = 0.20$ and three missing sampling dates (`NaN`):

$$
dN_t = f(N_t)\,dt + \sigma_{\text{proc}}\,dW_t, \qquad y_i = N_{t_i} + \varepsilon_i, \quad \varepsilon_i \sim \mathcal{N}(0, \sigma_{\text{obs}}^2).
$$

``` julia
rng = Random.Xoshiro(4801)
ts = collect(range(0.0, 20.0, length=121))
f_true(N) = 0.75 * N * (1.0 - N / 8.0)   # logistic drift peaking at N = 4

sde_drift!(du, u, p, t) = (du[1] = p.f(u[1]); nothing)
approx_f = BSplineApproximator(:f, (0.0, 11.0), 7; initial = N -> 0.5 * N * (1.0 - N / 8.0))

prob_gen = SDEPSMProblem(sde_drift!, 0.35, [1.5], (0.0, 20.0), [approx_f];
                         data_times=ts, data_values=zeros(length(ts), 1),
                         obs_noise=0.20)
beta_true = Float64[f_true(x) for x in range(0.0, 11.0, length=7)]
states_true, y_sde = simulate_sde(prob_gen, beta_true; rng=rng, dt=0.005,
                                  process_scale=1.0, obs_noise=[0.20])

# Mask 3 missing survey dates with NaN
y_masked = copy(y_sde)
y_masked[[30, 60, 90], 1] .= NaN
println("Simulated $(length(ts)) censuses with 3 missing (NaN) dates")
```

    Simulated 121 censuses with 3 missing (NaN) dates

## Fitting with Continuous-Discrete EKF + Laplace Smoothing

``` julia
prob_sde = SDEPSMProblem(sde_drift!, 0.35, [1.5], (0.0, 20.0), [approx_f];
    data_times = ts,
    data_values = y_masked,
    obs_noise = 0.30,       # initial guess — jointly estimated!
    estimate_noise = true)

sol_sde = solve(prob_sde, EKFSolver(maxiters=100, n_substeps=6, n_laml_outer=5))

println("EKF marginal log-likelihood:  ", round(sol_sde.convergence.loglik, digits=2))
println("Estimated process noise σ_p:  ", round(0.35 * sol_sde.convergence.process_scale, digits=3),
        " (true 0.350)")
println("Estimated obs noise σ_obs:    ", round(sol_sde.convergence.obs_noise[1], digits=3),
        " (true 0.200)")
println("Effective degrees of freedom: ", round(sol_sde.edf, digits=2))
```

    EKF marginal log-likelihood:  -11.85
    Estimated process noise σ_p:  0.342 (true 0.350)
    Estimated obs noise σ_obs:    0.198 (true 0.200)
    Effective degrees of freedom: 3.5

## Comparing Latent State Recovery vs Deterministic ODE Fit

We compare the RTS smoothed trajectory from `EKFSolver` against a
deterministic ODE fit (`LAML` on `PSMProblem`) on the same noisy,
partially missing dataset:

``` julia
prob_ode = PSMProblem(sde_drift!, [1.5], (0.0, 20.0), [approx_f];
    data_times = ts, data_values = y_masked, obs_to_state = [1])
sol_ode = solve(prob_ode, LAML(maxiters=50))

rmse_sde_state = sqrt(mean((sol_sde.convergence.smoothed_states[:, 1] .- states_true[:, 1]).^2))
rmse_ode_state = sqrt(mean((sol_ode.fitted_values[:, 1] .- states_true[:, 1]).^2))
@printf("Latent state RMSE — SDE CD-EKF smoother: %.3f  vs  Deterministic ODE: %.3f\n",
        rmse_sde_state, rmse_ode_state)

f_hat = sol_sde.unknown_functions[:f]
N_grid = range(2.0, 8.5, length=25)
@printf("Recovered drift f(N) RMSE on [2.0, 8.5]: %.3f\n",
        sqrt(mean((f_hat(N) - f_true(N))^2 for N in N_grid)))

tbl = compare_models(sol_ode => prob_ode, sol_sde => prob_sde;
                     names=["Deterministic ODE", "SDE CD-EKF"])
println(tbl)
```

    Latent state RMSE — SDE CD-EKF smoother: 0.124  vs  Deterministic ODE: 0.278
    Recovered drift f(N) RMSE on [2.0, 8.5]: 0.141
    ModelComparisonTable (2 models, sorted by :aicc):
      Model                |  EDF  |    LogLik   |     AIC     |    AICc     |   ΔAICc  | Weight |     BIC
      ----------------------------------------------------------------------------------------------------
      SDE CD-EKF           |  3.50 |     -11.850 |      30.703 |      30.981 |    0.000 |  1.000 |      40.404
      Deterministic ODE    |  3.95 |     -34.231 |      78.352 |      78.877 |   47.896 |  0.000 |      92.054

## Summary

- `SDEPSMProblem` and `EKFSolver` separate environmental process noise
  ($\hat\sigma_p \approx 0.34$ vs true $0.35$) from observation noise
  ($\hat\sigma_{\text{obs}} \approx 0.20$ vs true $0.20$) on a
  sufficiently sampled series ($n = 121$), while interpolating smoothly
  across missing `NaN` observations via RTS smoothing. Note that on
  shorter or coarser series (e.g., $n \le 60$), process and observation
  variance can trade off weakly in state-space models (Dennis et
  al. 2006; Auger-Méthé et al. 2016).
- `compare_models` compares deterministic ODE and stochastic SDE PSMs
  directly on a common information-criterion scale.
