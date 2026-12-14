# Bayesian Inference with MCMCSolver
Simon Frost
2026-12-13

- [Overview](#overview)
- [Example: Logistic Growth with Unknown Carrying
  Capacity](#example-logistic-growth-with-unknown-carrying-capacity)
  - [Generate Synthetic Data](#generate-synthetic-data)
  - [Plot the Data](#plot-the-data)
  - [Set Up PSM Problem](#set-up-psm-problem)
  - [Step 1: Run LAML to Calibrate
    Smoothing](#step-1-run-laml-to-calibrate-smoothing)
  - [Why Smoothing Matters for MCMC](#why-smoothing-matters-for-mcmc)
  - [Step 2: Run MCMCSolver with Calibrated
    Prior](#step-2-run-mcmcsolver-with-calibrated-prior)
  - [Posterior Trajectory
    Predictions](#posterior-trajectory-predictions)
  - [Unknown Function Credible
    Intervals](#unknown-function-credible-intervals)
  - [Posterior Distribution of Effective Degrees of
    Freedom](#posterior-distribution-of-effective-degrees-of-freedom)
  - [Posterior Roughness](#posterior-roughness)
  - [Posterior Diagnostics](#posterior-diagnostics)
  - [Comparison with LAML](#comparison-with-laml)
  - [Discussion](#discussion)
- [Diagnostic Plots](#diagnostic-plots)
- [Summary](#summary)

## Overview

While point estimation via LAML or Adam is fast, **fully Bayesian
inference** quantifies uncertainty in both parameter estimates and
unknown function reconstructions. `MCMCSolver` uses the No-U-Turn
Sampler (NUTS) to draw posterior samples, returning an
`MCMCChains.Chains` object for downstream analysis.

This vignette demonstrates:

1.  Setting up a PSM for Bayesian inference
2.  Calibrating the MCMC prior using LAML’s smoothing parameter
3.  Posterior trajectory predictions and credible intervals
4.  Computing the posterior distribution of effective degrees of freedom
    (EDF)
5.  Comparing MCMC and LAML estimates

## Example: Logistic Growth with Unknown Carrying Capacity

We model population growth where the per-capita growth rate `r(N)` is
unknown — it should decrease as N approaches carrying capacity K.

True model: `dN/dt = r(N) · N` where `r(N) = r₀(1 - N/K)` with
`r₀ = 0.5`, `K = 100`.

``` julia
using PartiallySpecifiedModels
using OrdinaryDiffEq
using Plots
using Statistics
using LinearAlgebra
using MCMCChains
using Random
Random.seed!(42)

# NaN-safe helpers
nanmedian(x) = median(filter(!isnan, x))
nanquantile(x, q) = quantile(filter(!isnan, x), q)
```

    nanquantile (generic function with 1 method)

### Generate Synthetic Data

``` julia
function logistic!(du, u, p, t)
    du[1] = p.r(u[1]) * u[1]
end

# True per-capita rate: r(N) = 0.5 * (1 - N/100)
r_true(N) = 0.5 * (1.0 - N / 100.0)

true_p = (; r = r_true)
tspan = (0.0, 20.0)
sol_true = solve(ODEProblem(logistic!, [10.0], tspan, true_p), Tsit5(); saveat=0.5)
t_data = sol_true.t
N_true = [u[1] for u in sol_true.u]
σ_noise = 3.0
N_obs = N_true .+ σ_noise .* randn(length(N_true))
N_obs = max.(N_obs, 0.1)  # keep positive
data_matrix = reshape(N_obs, :, 1)
println("Population range in data: [$(round(minimum(N_obs), digits=1)), $(round(maximum(N_obs), digits=1))]")
```

    Population range in data: [8.9, 105.5]

### Plot the Data

``` julia
t_fine = range(tspan..., length=200)
sol_fine = solve(ODEProblem(logistic!, [10.0], tspan, true_p), Tsit5(); saveat=collect(t_fine))
N_fine = [u[1] for u in sol_fine.u]

p_data = plot(t_fine, N_fine, label="True trajectory", lw=2, color=:black,
    xlabel="Time", ylabel="Population N",
    title="Logistic Growth — Data")
scatter!(p_data, t_data, N_obs, label="Observed (σ=$σ_noise)", ms=4, color=:steelblue, alpha=0.7)
p_data
```

<div id="fig-data">

![](14_mcmc_files/figure-commonmark/fig-data-output-1.svg)

Figure 1: Observed data (circles) vs true trajectory (line)

</div>

### Set Up PSM Problem

An important consideration with nonparametric unknown functions is that
**estimation is only reliable where data is informative**. The
population in this model ranges from ~10 to ~105, so we set the B-spline
domain to `(5, 110)` — slightly beyond the observed data range, but not
so far that large extrapolation regions dominate the fit.

We use 12 knots to give the spline enough flexibility to capture the
shape of `r(N)` across the full data range.

``` julia
N_lo, N_hi = 5.0, 110.0
n_knots = 12
uf_r = BSplineApproximator(:r, (N_lo, N_hi), n_knots; initial=0.3)

prob = PSMProblem(logistic!, [10.0], tspan, [uf_r];
    data_times=collect(t_data),
    data_values=Float64.(data_matrix),
    obs_to_state=[1],
    known_params=NamedTuple(),
    likelihood=GaussianLikelihood())
```

    PSMProblem{typeof(logistic!), Vector{Float64}, GaussianLikelihood, Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}}(logistic!, [10.0], (0.0, 20.0), BSplineApproximator[BSplineApproximator(:r, (5.0, 110.0), 12, PartiallySpecifiedModels.var"#6#7"{Float64}(0.3))], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 19.5, 20.0], [8.909927555644668; 13.240842524024732; … ; 97.31083844618732; 99.33886943440814;;], [1.0; 1.0; … ; 1.0; 1.0;;], [1], NamedTuple(), GaussianLikelihood(), Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), Dict{Symbol, Any}(), false, Float64[], nothing, nothing, Int64[])

### Step 1: Run LAML to Calibrate Smoothing

Before running MCMC, we first fit with LAML to obtain the data-driven
smoothing parameter λ. This will inform the MCMC prior.

``` julia
sol_laml = solve(prob, LAML(maxiters=200, verbose=false))
λ_laml = sol_laml.smoothing_params[1]
edf_laml = sol_laml.edf
println("LAML smoothing parameter: λ = $(round(λ_laml, digits=4))")
println("LAML effective degrees of freedom: EDF = $(round(edf_laml, digits=2))")
```

    LAML smoothing parameter: λ = 1.205533006067e8
    LAML effective degrees of freedom: EDF = 2.0

### Why Smoothing Matters for MCMC

The `MCMCSolver` places a smoothing prior on the B-spline coefficients:

$$\log p(\boldsymbol{\beta} | \lambda) \propto -\frac{\lambda}{2} \boldsymbol{\beta}^\top \mathbf{S} \boldsymbol{\beta}$$

where **S** is the second-derivative penalty matrix. The `prior_scale`
parameter controls this: the effective λ = 1/`prior_scale`. If
`prior_scale` is too large (penalty too weak), the posterior samples
will be **wigglier** than the LAML estimate, because there is
insufficient smoothing.

We calibrate `prior_scale` from LAML’s $\lambda$, with one important
safeguard. Because the true $r(N) = 0.5(1 - N/100)$ is exactly linear —
lying in the null space of the second-derivative penalty $\mathbf{S}$ —
LAML drives $\lambda$ to $\sim 10^7$ (`EDF ≈ 2.0`). Passing the raw
reciprocal $1/\lambda \approx 10^{-8}$ straight into `prior_scale` would
also tighten `MCMCSolver`’s broad ridge prior
(`‖β‖² / (100 · prior_scale)`), severely shrinking the linear null space
toward zero! Clamping `prior_scale = clamp(1.0 / λ_laml, 0.05, 10.0)`
(or using `sample_smoothing=true` to infer $\lambda$ hierarchically
alongside $\boldsymbol{\beta}$) keeps the roughness penalty strong
without biasing the intercept and slope:

``` julia
prior_scale_calibrated = clamp(1.0 / λ_laml, 0.05, 10.0)
println("LAML 1/λ = $(round(1.0 / λ_laml; sigdigits=3)) -> clamped prior_scale = $(prior_scale_calibrated)")
```

    LAML 1/λ = 8.3e-9 -> clamped prior_scale = 0.05

### Step 2: Run MCMCSolver with Calibrated Prior

``` julia
sol = solve(prob, MCMCSolver(
    n_samples=1000, n_warmup=500,
    target_accept=0.8,
    prior_scale=prior_scale_calibrated,
    verbose=false))
```

    PSMSolution((r = [0.4383868964733287, 0.3991958497663028, 0.358938493677964, 0.32427286188647375, 0.2931621125195087, 0.25407825484635804, 0.20191670238397041, 0.15164812322893229, 0.10046480695309473, 0.050904880988334934, 0.002895466598340791, -0.05708659193293514]), 93.57791341731682, 294.12014760018724, 12.0, Float64[], [10.0; 12.296796822748735; … ; 100.93871179989348; 100.94575547682344;;], [8.909927555644668; 13.240842524024732; … ; 97.31083844618732; 99.33886943440814;;], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 19.5, 20.0], Dict{Symbol, Any}(:r => DataInterpolations.CubicSpline{Vector{Float64}, Vector{Float64}, Vector{Float64}, DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}, Vector{Float64}, Vector{Float64}, Float64, FindFirstFunctions.SearchProperties{Float64}}([0.4383868964733287, 0.3991958497663028, 0.358938493677964, 0.32427286188647375, 0.2931621125195087, 0.25407825484635804, 0.20191670238397041, 0.15164812322893229, 0.10046480695309473, 0.050904880988334934, 0.002895466598340791, -0.05708659193293514], [5.0, 14.545454545454545, 24.09090909090909, 33.63636363636363, 43.18181818181818, 52.72727272727273, 62.27272727272727, 71.81818181818181, 81.36363636363636, 90.9090909090909, 100.45454545454545, 110.0], Float64[], DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}(Float64[], Float64[]), [0.0, 9.545454545454545, 9.545454545454545, 9.545454545454543, 9.545454545454547, 9.545454545454547, 9.545454545454547, 9.54545454545454, 9.545454545454547, 9.545454545454547, 9.545454545454547, 9.545454545454547], [0.0, -3.9283800087384e-5, 8.69183648998149e-5, 5.9827287382642045e-5, -9.21372976317175e-5, -0.0002163099907596936, 9.620661060373089e-5, -4.3863515497796424e-5, 1.9011700847740236e-5, 7.471751626488107e-5, -0.00021578005132405663, 0.0], DataInterpolations.ExtrapolationType.Linear, DataInterpolations.ExtrapolationType.Linear, FindFirstFunctions.Guesser{Vector{Float64}}([5.0, 14.545454545454545, 24.09090909090909, 33.63636363636363, 43.18181818181818, 52.72727272727273, 62.27272727272727, 71.81818181818181, 81.36363636363636, 90.9090909090909, 100.45454545454545, 110.0], Base.RefValue{Int64}(1), true), FindFirstFunctions.SearchProperties{Float64}(true, true, false, false, true, 5.0, 0.10476190476190476), FindFirstFunctions.KIND_UNIFORM_STEP, false)), MCMC chain (1000×13×1 Array{Float64, 3}))

### Posterior Trajectory Predictions

We draw posterior predictive trajectories by simulating the ODE for each
MCMC sample:

``` julia
chains = sol.convergence
sample_matrix = Array(chains)
n_samp = size(sample_matrix, 1)
np = PartiallySpecifiedModels.nparams(uf_r)
n_plot = min(n_samp, 200)

t_pred = collect(range(tspan..., length=100))
trajectories = zeros(n_plot, length(t_pred))
quiet = DEVerbosity(SciMLLogging.None())   # no solver warnings: failed draws are counted instead

knots_x = collect(range(N_lo, N_hi, length=uf_r.nknots))

for i in 1:n_plot
    params_i = sample_matrix[i, 1:np]
    ev = PartiallySpecifiedModels.build_bspline_evaluator(knots_x, params_i)
    pred = solve(ODEProblem(logistic!, [10.0], tspan, (; r = ev)), Tsit5();
                 saveat=t_pred, abstol=1e-8, reltol=1e-8, verbose=quiet)
    # a draw whose trajectory cannot be integrated is left out (NaN) and counted below;
    # any other error is a bug and stops the render
    if SciMLBase.successful_retcode(pred)
        trajectories[i, :] = [u[1] for u in pred.u]
    else
        trajectories[i, :] .= NaN
    end
end
n_failed = count(isnan, trajectories[:, 1])
println("$(n_failed) of $(n_plot) posterior draws could not be integrated and are left out")
```

    0 of 200 posterior draws could not be integrated and are left out

``` julia
p_traj = plot(xlabel="Time", ylabel="Population N",
    title="Posterior Predictive Trajectories", legend=:bottomright)
for i in 1:n_plot
    plot!(p_traj, t_pred, trajectories[i, :], color=:grey, alpha=0.05, label="")
end
traj_med = [nanmedian(trajectories[:, j]) for j in 1:length(t_pred)]
traj_lo = [nanquantile(trajectories[:, j], 0.025) for j in 1:length(t_pred)]
traj_hi = [nanquantile(trajectories[:, j], 0.975) for j in 1:length(t_pred)]
plot!(p_traj, t_pred, traj_med, ribbon=(traj_med .- traj_lo, traj_hi .- traj_med),
    fillalpha=0.2, color=:dodgerblue, lw=2, label="Posterior median + 95% CI")
plot!(p_traj, t_fine, N_fine, color=:black, lw=2, ls=:dash, label="True")
scatter!(p_traj, t_data, N_obs, ms=4, color=:steelblue, alpha=0.7, label="Data")
p_traj
```

<div id="fig-posterior-traj">

![](14_mcmc_files/figure-commonmark/fig-posterior-traj-output-1.svg)

Figure 2: Posterior predictive trajectories (grey) with data and true
trajectory

</div>

### Unknown Function Credible Intervals

``` julia
N_range = range(N_lo, N_hi, length=80)
r_samples = zeros(n_samp, length(N_range))

for i in 1:n_samp
    params_i = sample_matrix[i, 1:np]
    ev = PartiallySpecifiedModels.build_bspline_evaluator(knots_x, params_i)
    for (j, N) in enumerate(N_range)
        r_samples[i, j] = ev(N)
    end
end

r_lower = [quantile(r_samples[:, j], 0.025) for j in 1:length(N_range)]
r_upper = [quantile(r_samples[:, j], 0.975) for j in 1:length(N_range)]
r_median = [quantile(r_samples[:, j], 0.5) for j in 1:length(N_range)]
r_true_vals = [r_true(N) for N in N_range]
```

    80-element Vector{Float64}:
      0.475
      0.46835443037974683
      0.4617088607594937
      0.4550632911392405
      0.44841772151898734
      0.4417721518987342
      0.435126582278481
      0.42848101265822786
      0.4218354430379747
      0.4151898734177215
      ⋮
      0.0031645569620253333
     -0.0034810126582278667
     -0.010126582278480956
     -0.016772151898734156
     -0.023417721518987356
     -0.030063291139240556
     -0.036708860759493644
     -0.043354430379746844
     -0.050000000000000044

``` julia
N_data_max = maximum(N_obs)
p_uf = plot(collect(N_range), r_median, ribbon=(r_median .- r_lower, r_upper .- r_median),
    fillalpha=0.25, color=:dodgerblue, lw=2, label="Posterior median + 95% CI",
    xlabel="Population N", ylabel="r(N)",
    title="Unknown Function r(N) — Posterior")
plot!(p_uf, collect(N_range), r_true_vals, color=:black, lw=2, ls=:dash, label="True r(N)")
hline!(p_uf, [0.0], color=:grey, ls=:dot, label="")
vspan!(p_uf, [N_data_max, N_hi], color=:orange, alpha=0.08, label="Beyond data range")
p_uf
```

<div id="fig-uf-ci">

![](14_mcmc_files/figure-commonmark/fig-uf-ci-output-1.svg)

Figure 3: Posterior credible interval for the unknown function r(N)

</div>

### Posterior Distribution of Effective Degrees of Freedom

The effective degrees of freedom (EDF) measures the complexity of the
fitted spline. For a penalized spline with penalty matrix **S** and
smoothing parameter λ, the EDF is:

$$\text{EDF} = \text{tr}\left[(\mathbf{J}^\top \mathbf{W} \mathbf{J} + \lambda \mathbf{S})^{-1} \mathbf{J}^\top \mathbf{W} \mathbf{J}\right]$$

We compute a posterior distribution of EDF by evaluating this at each
MCMC sample. Since the Jacobian **J** depends on the ODE solution (which
changes with each sample), we use a finite-difference approximation:

``` julia
# Penalty matrix — must use PartiallySpecifiedModels.penalty_matrix(uf_r) which uses unit-interval
# knots, matching what the LAML solver uses internally
S = PartiallySpecifiedModels.penalty_matrix(uf_r)
λ_eff = 1.0 / prior_scale_calibrated  # effective λ used by MCMCSolver

# Compute posterior EDF for each sample
edf_posterior = zeros(n_samp)
roughness = zeros(n_samp)

for i in 1:n_samp
    beta_i = sample_matrix[i, 1:np]
    roughness[i] = dot(beta_i, S * beta_i)

    ev_i = PartiallySpecifiedModels.build_bspline_evaluator(knots_x, beta_i)
    pred_i = solve(ODEProblem(logistic!, [10.0], tspan, (; r = ev_i)), Tsit5();
                   saveat=collect(t_data), abstol=1e-8, reltol=1e-8, verbose=quiet)
    # a draw whose trajectory cannot be integrated has no EDF (NaN, counted below); any other
    # error is a bug and stops the render
    if !SciMLBase.successful_retcode(pred_i)
        edf_posterior[i] = NaN
        continue
    end
    y_base = [pred_i[1, k] for k in 1:length(t_data)]

    # Jacobian via forward finite differences
    J_i = zeros(length(t_data), np)
    ε = 1e-5
    for p_idx in 1:np
        beta_pert = copy(beta_i)
        beta_pert[p_idx] += ε
        ev_pert = PartiallySpecifiedModels.build_bspline_evaluator(knots_x, beta_pert)
        pred_pert = solve(ODEProblem(logistic!, [10.0], tspan, (; r = ev_pert)), Tsit5();
                          saveat=collect(t_data), abstol=1e-8, reltol=1e-8, verbose=quiet)
        J_i[:, p_idx] = ([pred_pert[1, k] for k in 1:length(t_data)] .- y_base) ./ ε
    end

    JWJ = J_i' * J_i
    H_i = JWJ + λ_eff * S
    edf_posterior[i] = tr(H_i \ JWJ)
end
edf_valid = filter(isfinite, edf_posterior)
println("$(n_samp - length(edf_valid)) of $(n_samp) posterior draws have no EDF (integration failed)")
```

    0 of 1000 posterior draws have no EDF (integration failed)

``` julia
p_edf = histogram(edf_valid, bins=30, normalize=:pdf, alpha=0.6, color=:dodgerblue,
    xlabel="Effective Degrees of Freedom", ylabel="Density",
    title="Posterior Distribution of EDF", label="Posterior EDF")
vline!(p_edf, [edf_laml], color=:red, lw=2, ls=:dash,
    label="LAML EDF = $(round(edf_laml, digits=2))")
vline!(p_edf, [median(edf_valid)], color=:dodgerblue, lw=2,
    label="Posterior median = $(round(median(edf_valid), digits=2))")
p_edf
```

<div id="fig-edf-posterior">

![](14_mcmc_files/figure-commonmark/fig-edf-posterior-output-1.svg)

Figure 4: Posterior distribution of effective degrees of freedom (EDF)

</div>

    EDF summary:
      LAML point estimate: 2.0
      Posterior median:    3.7
      Posterior mean:      3.7
      95% CI:              [3.56, 3.83]

### Posterior Roughness

The roughness penalty `β'Sβ` provides a direct measure of function
complexity — higher values mean a wigglier estimated function:

``` julia
p_rough = histogram(roughness, bins=30, normalize=:pdf, alpha=0.6, color=:teal,
    xlabel="Roughness (β'Sβ)", ylabel="Density",
    title="Posterior Distribution of Roughness", label="Posterior")
β_laml = collect(sol_laml.parameters)[1:np]
roughness_laml = dot(β_laml, S * β_laml)
vline!(p_rough, [roughness_laml], color=:red, lw=2, ls=:dash,
    label="LAML = $(round(roughness_laml, digits=4))")
vline!(p_rough, [median(roughness)], color=:teal, lw=2,
    label="Posterior median = $(round(median(roughness), digits=4))")
p_rough
```

<div id="fig-roughness">

![](14_mcmc_files/figure-commonmark/fig-roughness-output-1.svg)

Figure 5: Posterior distribution of spline roughness β’Sβ

</div>

### Posterior Diagnostics

#### Trace Plots

``` julia
param_names = names(chains, :parameters)
n_show = min(4, length(param_names))
p_traces = plot(layout=(n_show, 1), size=(700, 150 * n_show))
for i in 1:n_show
    vals = Array(chains[:, param_names[i], :])[:, 1]
    plot!(p_traces, vals, subplot=i, label="", color=:steelblue, alpha=0.7,
        title="β[$i]",
        xlabel= i == n_show ? "Iteration" : "", ylabel="Value")
end
p_traces
```

<div id="fig-trace">

![](14_mcmc_files/figure-commonmark/fig-trace-output-1.svg)

Figure 6: Trace plots for selected B-spline coefficients

</div>

#### Numerical Summary

    Posterior r(N) at selected points:
      r(10): median=0.4197 [0.3651, 0.4806] (true: 0.45)
      r(25): median=0.3625 [0.3423, 0.3842] (true: 0.375)
      r(50): median=0.261 [0.2306, 0.2946] (true: 0.25)
      r(75): median=0.1296 [0.1107, 0.1508] (true: 0.125)
      r(100): median=0.0086 [0.0002, 0.0161] (true: 0.0)

### Comparison with LAML

``` julia
r_laml = sol_laml.unknown_functions[:r]
r_laml_vals = [r_laml(N) for N in N_range]
```

    80-element Vector{Float64}:
      0.4659180868485164
      0.4594880858926255
      0.45305808493659666
      0.44662808398029186
      0.4401980830235731
      0.43376808206630246
      0.4273380811083419
      0.42090808014955355
      0.4144780791896421
      0.4080480782272151
      ⋮
      0.009387884346791837
      0.002957878536018965
     -0.003472127299948701
     -0.009902133157314506
     -0.016332139032512096
     -0.022762144921975175
     -0.029192150822137258
     -0.03562215672943205
     -0.04205216264029321

``` julia
p_comp = plot(collect(N_range), r_median, ribbon=(r_median .- r_lower, r_upper .- r_median),
    fillalpha=0.2, color=:dodgerblue, lw=2, label="MCMC (median + 95% CI)",
    xlabel="Population N", ylabel="r(N)",
    title="MCMC vs LAML — Unknown Function r(N)")
plot!(p_comp, collect(N_range), r_laml_vals, color=:red, lw=2, label="LAML")
plot!(p_comp, collect(N_range), r_true_vals, color=:black, lw=2, ls=:dash, label="True r(N)")
hline!(p_comp, [0.0], color=:grey, ls=:dot, label="")
vspan!(p_comp, [N_data_max, N_hi], color=:orange, alpha=0.08, label="Beyond data range")
p_comp
```

<div id="fig-comparison">

![](14_mcmc_files/figure-commonmark/fig-comparison-output-1.svg)

Figure 7: MCMC posterior vs LAML point estimate for r(N)

</div>

### Discussion

**Why MCMC can be wigglier than LAML:** The key difference is how
smoothing is handled:

- **LAML** optimizes the smoothing parameter λ by maximizing the
  Laplace-approximate marginal likelihood. This automatically balances
  data fit against complexity, and λ is estimated from the data.
- **MCMCSolver** uses λ as a fixed prior hyperparameter
  (`prior_scale = 1/λ`). If this is set too low (weak penalty), the
  posterior samples will be undersmoothed and wiggly.

The solution demonstrated here is to **calibrate the MCMC prior using
LAML’s estimate** with a lower floor
(`prior_scale = clamp(1/λ_LAML, 0.05, 10.0)`), or alternatively pass
`sample_smoothing=true` so NUTS samples $\log \lambda$ hierarchically.
The floor is essential whenever the true function is close to linear
(where LAML drives $\lambda \to \infty$): an unclamped `1/λ_LAML` of
$10^{-8}$ would collapse the broad ridge prior on $\boldsymbol{\beta}$
and bias the posterior toward zero. With the floor in place, MCMC
recovers $r(N)$ accurately across the data range while quantifying full
posterior uncertainty.

**Posterior EDF interpretation:** The EDF distribution shows how much
complexity the data supports. Values close to the number of knots
indicate overfitting risk, while low values suggest the function is
well-constrained. The posterior spread in EDF reflects **uncertainty
about model complexity** — a feature unique to Bayesian approaches.

## Diagnostic Plots

A standard 4-panel diagnostic display assesses residual behaviour for
the MCMC fit. The QQ plot checks normality of standardized residuals,
“Residuals vs Fitted” detects systematic patterns, the histogram
visualises the residual distribution, and “Observed vs Fitted” checks
overall calibration.

``` julia
diag = psm_appraise(sol)

p_qq = scatter(diag.qq_theoretical, diag.qq_sample,
    xlabel="Theoretical quantiles", ylabel="Sample quantiles",
    title="QQ Plot of Residuals", ms=3, legend=false, color=:steelblue)
mn, mx = extrema(vcat(diag.qq_theoretical, diag.qq_sample))
plot!(p_qq, [mn, mx], [mn, mx], color=:red, ls=:dash, label="")

p_rf = scatter(diag.fitted, diag.residuals,
    xlabel="Fitted values", ylabel="Residuals",
    title="Residuals vs Fitted", ms=3, legend=false, color=:steelblue)
hline!(p_rf, [0], color=:gray, ls=:dot)

p_hist = histogram(diag.residuals, normalize=:pdf,
    xlabel="Residuals", ylabel="Density",
    title="Histogram of Residuals", legend=false, color=:steelblue, alpha=0.7)

p_of = scatter(diag.observed, diag.fitted,
    xlabel="Observed", ylabel="Fitted",
    title="Observed vs Fitted", ms=3, legend=false, color=:steelblue)
mn2, mx2 = extrema(vcat(diag.observed, diag.fitted))
plot!(p_of, [mn2, mx2], [mn2, mx2], color=:red, ls=:dash, label="")

plot(p_qq, p_rf, p_hist, p_of, layout=(2, 2), size=(700, 600))
```

![](14_mcmc_files/figure-commonmark/cell-21-output-1.svg)

    Durbin-Watson: 1.224

> [!TIP]
>
> ### See Also
>
> - [Vignette 19:
>   Pseudo-Marginal](../19_pseudo_marginal/19_pseudo_marginal.qmd) —
>   Bayesian inference with probabilistic ODE likelihood
> - [Vignette 24: Variational](../24_variational/24_variational.qmd) —
>   fast approximate Bayesian inference
> - [Vignette 29: Bootstrap](../29_bootstrap/29_bootstrap.qmd) —
>   frequentist uncertainty via resampling

## Summary

| Feature | MCMCSolver |
|----|----|
| **Inference type** | Fully Bayesian (NUTS/HMC) |
| **Output** | `MCMCChains.Chains` |
| **Uncertainty** | Full posterior, credible intervals |
| **Prior calibration** | Use `prior_scale = clamp(1/λ_LAML, 0.05, 10.0)` or `sample_smoothing=true` |
| **EDF** | Posterior distribution via hat matrix at each sample |
| **Best for** | Uncertainty quantification, model comparison |

`MCMCSolver` complements the point estimation solvers (LAML, Adam) by
providing full posterior distributions. For best results, calibrate the
smoothing prior using LAML’s data-driven λ estimate.
