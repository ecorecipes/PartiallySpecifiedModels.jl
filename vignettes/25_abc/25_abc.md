# Likelihood-Free Inference with ABC-SMC
Simon Frost
2026-12-13

- [Overview](#overview)
- [Exponential Decay with Unknown
  Rate](#exponential-decay-with-unknown-rate)
- [ABC-SMC Fit](#abc-smc-fit)
  - [Recovered Function](#recovered-function)
  - [Trajectory Fit](#trajectory-fit)
  - [Tolerance Schedule](#tolerance-schedule)
  - [Summary](#summary)
- [Diagnostic Plots](#diagnostic-plots)
- [When to Use ABC](#when-to-use-abc)

## Overview

The `ABCSolver` implements **Approximate Bayesian Computation with
Sequential Monte Carlo** (ABC-SMC), a likelihood-free inference method.
Instead of evaluating a likelihood function, ABC:

1.  Samples parameter proposals from a prior (or previous generation)
2.  Simulates the model forward with each proposal
3.  Compares simulated data to observed data using a **summary
    statistic** (e.g., RMSE)
4.  Accepts proposals whose simulations are sufficiently close to the
    data

ABC-SMC refines the tolerance $\epsilon$ over generations, progressively
concentrating particles near the posterior.

``` julia
using PartiallySpecifiedModels
using OrdinaryDiffEq
using Plots
using Statistics
using Random
Random.seed!(42)
```

    TaskLocalRNG()

## Exponential Decay with Unknown Rate

``` julia
function decay!(du, u, p, t)
    du[1] = -p.f(u[1])
end

sol_true = solve(ODEProblem(decay!, [5.0], (0.0, 10.0), (; f=x -> 0.5*x)),
                 Tsit5(); saveat=0.5)
t_data = collect(sol_true.t)
data_vals = [sol_true.u[i][1] + 0.1 * randn() for i in 1:length(t_data)]
data_matrix = reshape(max.(data_vals, 0.01), :, 1)
```

    21×1 Matrix{Float64}:
     5.078835560160429
     3.806018088128275
     2.9452738875846727
     2.2885047067990136
     1.7691735600800715
     1.42526611745567
     1.0243509034466096
     0.9320342398810463
     0.8205364655182538
     0.49158172632737357
     ⋮
     0.189597201357886
     0.23682834647207915
     0.2462247887066572
     0.1305006966182323
     0.06210245253453314
     0.03389718267468901
     0.17249536167482685
     0.06894633070068684
     0.05378516497156837

## ABC-SMC Fit

``` julia
uf = BSplineApproximator(:f, (0.01, 5.5), 6)

prob = PSMProblem(decay!, [5.0], (0.0, 10.0), [uf];
    data_times=t_data, data_values=Float64.(data_matrix),
    obs_to_state=[1], known_params=NamedTuple())

sol_abc = solve(prob, ABCSolver(n_particles=500, n_generations=10,
                                 prior_scale=2.0, verbose=false))
sol_laml = solve(prob, LAML(maxiters=50, verbose=false))
```

    ┌ Warning: ABC-SMC gen 1: effective sample size 23.6 < N/2 = 250.0; importance weights are highly concentrated
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/abc_solver.jl:102
    ┌ Warning: ABC-SMC gen 2: effective sample size 33.2 < N/2 = 250.0; importance weights are highly concentrated
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/abc_solver.jl:102
    ┌ Warning: ABC-SMC gen 3: effective sample size 8.2 < N/2 = 250.0; importance weights are highly concentrated
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/abc_solver.jl:102
    ┌ Warning: ABC-SMC gen 4: effective sample size 29.8 < N/2 = 250.0; importance weights are highly concentrated
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/abc_solver.jl:102
    ┌ Warning: ABC-SMC gen 5: effective sample size 32.5 < N/2 = 250.0; importance weights are highly concentrated
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/abc_solver.jl:102
    ┌ Warning: ABC-SMC gen 6: effective sample size 62.4 < N/2 = 250.0; importance weights are highly concentrated
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/abc_solver.jl:102
    ┌ Warning: ABC-SMC gen 7: effective sample size 62.3 < N/2 = 250.0; importance weights are highly concentrated
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/abc_solver.jl:102
    ┌ Warning: ABC-SMC gen 8: effective sample size 112.2 < N/2 = 250.0; importance weights are highly concentrated
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/abc_solver.jl:102
    ┌ Warning: ABC-SMC gen 9: effective sample size 111.6 < N/2 = 250.0; importance weights are highly concentrated
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/abc_solver.jl:102
    ┌ Warning: ABC-SMC gen 10: effective sample size 154.7 < N/2 = 250.0; importance weights are highly concentrated
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/abc_solver.jl:102

    PSMSolution((f = [-0.008668260255731908, 0.5407481000910439, 1.112238098841244, 1.7087111340699872, 2.31719978384505, 2.9279118942737568]), 0.04733214341488775, 0.09205862537441037, 2.522979286199841, [0.014761104153828282], [5.0; 3.8433410141686966; … ; 0.06956927066410715; 0.060313448621060424;;], [5.078835560160429; 3.806018088128275; … ; 0.06894633070068684; 0.05378516497156837;;], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0], Dict{Symbol, Any}(:f => DataInterpolations.CubicSpline{Vector{Float64}, Vector{Float64}, Vector{Float64}, DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}, Vector{Float64}, Vector{Float64}, Float64, FindFirstFunctions.SearchProperties{Float64}}([-0.008668260255731908, 0.5407481000910439, 1.112238098841244, 1.7087111340699872, 2.31719978384505, 2.9279118942737568], [0.01, 1.108, 2.206, 3.304, 4.402, 5.5], Float64[], DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}(Float64[], Float64[]), [0.0, 1.098, 1.0979999999999999, 1.0979999999999999, 1.0980000000000003, 1.0979999999999999], [0.0, 0.021602875360231512, 0.023443666939857305, 0.008956996970833233, 0.0005271574550677631, 0.0], DataInterpolations.ExtrapolationType.Linear, DataInterpolations.ExtrapolationType.Linear, FindFirstFunctions.Guesser{Vector{Float64}}([0.01, 1.108, 2.206, 3.304, 4.402, 5.5], Base.RefValue{Int64}(1), true), FindFirstFunctions.SearchProperties{Float64}(true, false, false, false, false, 0.0, 0.0), FindFirstFunctions.KIND_LINEAR_SCAN, false)), (V_beta = [0.06051325308923046 -0.016089666174380055 … 0.012375454293005253 0.03739475560402239; -0.016089666174380055 0.060348672082630825 … -0.08080255085274395 -0.14920966939342678; … ; 0.012375454293005253 -0.08080255085274395 … 0.8721837460759644 1.492351768145126; 0.03739475560402239 -0.14920966939342678 … 1.492351768145126 3.114884266689545], sigma2 = 0.004982330582421949, converged = true, iterations = 10, reason = :converged_tol, laml_failures = 0, criterion = :working, laml = 48.582144929454095, stationarity = 2.8124331596934837e-7, smoothing_advanced = true, smoothing_fixed = false, solver = :LAML, smoothing_state = (beta = [-0.008668260255731908, 0.5407481000910439, 1.112238098841244, 1.7087111340699872, 2.31719978384505, 2.9279118942737568], lambda = [0.014761104153828282], penalties = [[200.9569377990431 -455.7416267942584 … 21.531100478468893 -3.5885167464114853; -455.7416267942584 1234.4497607655503 … -129.18660287081337 21.53110047846891; … ; 21.531100478468897 -129.18660287081337 … 1234.4497607655503 -455.74162679425854; -3.5885167464114853 21.531100478468915 … -455.74162679425854 200.95693779904317]], offsets = [0], sizes = [6], ranks = [4], information = [15.756449198295766 9.117910937266428 … 0.036110141935738686 0.024980989078719238; 9.117910937266428 12.395537359407962 … 0.41018364040841726 0.036253971979862104; … ; 0.036110141935738686 0.41018364040841726 … 0.3685109267176011 0.01779877322548057; 0.024980989078719238 0.036253971979862104 … 0.01779877322548057 0.0009688649564849394], rss = 0.09205862537441037, residual_dof = 19, covariance_ridge = [1.8723795487581833e-11, 3.0618378850736656e-11, 2.7654112809445913e-11, 2.661090775414851e-11, 1.8591352418046292e-11, 2.9683151542425533e-12], coefficient_score = [-8.75334690980667e-8, 1.1893690348013797e-6, -4.638664277203941e-7, 2.5748070922593236e-7, -2.1180209793664195e-7, -2.165498589885677e-8], names = (:f,), data_weights = [1.0; 1.0; … ; 1.0; 1.0;;], jac = :auto), ridge = false, final_parameter_step = 1.0984793842121532e-7, deferral_cap_hits = 0))

### Recovered Function

``` julia
f_abc = sol_abc.unknown_functions[:f]
f_laml = sol_laml.unknown_functions[:f]
f_true(u) = 0.5 * u
u_grid = range(0.01, 5.5, length=100)

p1 = plot(u_grid, f_true.(u_grid), label="True f(u)", lw=2, color=:black,
          xlabel="u", ylabel="f(u)", title="ABC vs LAML: Decay Rate")
plot!(p1, u_grid, [f_abc(x) for x in u_grid], label="ABC-SMC", lw=2)
plot!(p1, u_grid, [f_laml(x) for x in u_grid], label="LAML", lw=2, ls=:dash)
p1
```

![](25_abc_files/figure-commonmark/cell-5-output-1.svg)

Note that ABC-SMC may underestimate f(u) at high u values (near u=5).
This is expected: in exponential decay, the trajectory passes through
high u values very quickly (only at the start), providing little data to
constrain f there. ABC-SMC, being a sampling method with finite
particles, struggles to pin down regions of the parameter space that
weakly influence the trajectory. LAML, using gradient-based optimization
and automatic smoothing, extrapolates more effectively from the
data-rich low-u region.

### Trajectory Fit

``` julia
p2 = plot(t_data, data_matrix[:, 1], seriestype=:scatter, label="Data",
          xlabel="Time", ylabel="u", title="Trajectory", ms=4, alpha=0.6)
plot!(p2, t_data, sol_abc.fitted_values[:, 1], label="ABC-SMC", lw=2)
plot!(p2, t_data, sol_laml.fitted_values[:, 1], label="LAML", lw=2, ls=:dash)
p2
```

![](25_abc_files/figure-commonmark/cell-6-output-1.svg)

### Tolerance Schedule

``` julia
if haskey(sol_abc.convergence, :tolerance_history)
    eps_hist = sol_abc.convergence[:tolerance_history]
    p3 = plot(1:length(eps_hist), eps_hist, label="ε", xlabel="Generation",
              ylabel="Tolerance", title="ABC Tolerance Schedule", lw=2, marker=:circle)
    p3
end
```

![](25_abc_files/figure-commonmark/cell-7-output-1.svg)

### Summary

``` julia
println("ABC:  loss=$(round(sol_abc.data_loss, digits=4)), f(3)=$(round(f_abc(3.0), digits=3))")
println("LAML: loss=$(round(sol_laml.data_loss, digits=4)), f(3)=$(round(f_laml(3.0), digits=3))")
println("True: f(3)=$(round(f_true(3.0), digits=3))")
if haskey(sol_abc.convergence, :n_accepted)
    println("ABC accepted: $(sol_abc.convergence[:n_accepted]) / $(sol_abc.convergence[:n_total]) particles")
end
```

    ABC:  loss=1.4703, f(3)=1.648
    LAML: loss=0.0921, f(3)=1.542
    True: f(3)=1.5

## Diagnostic Plots

A standard 4-panel diagnostic display assesses residual behaviour. The
QQ plot checks normality of standardized residuals, “Residuals vs
Fitted” detects systematic patterns, the histogram visualises the
residual distribution, and “Observed vs Fitted” checks overall
calibration.

``` julia
diag = psm_appraise(sol_abc)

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

![](25_abc_files/figure-commonmark/cell-9-output-1.svg)

    Durbin-Watson: 0.258

## When to Use ABC

- **Likelihood-free**: Works when the likelihood function is unavailable
  or intractable
- **Robust**: No gradients needed — handles any model that can be
  simulated
- **Flexible summary statistics**: Can encode domain knowledge about
  what aspects of the data matter
- **Tradeoff**: Computationally expensive (many simulations), less
  efficient than gradient-based methods
- Best for **complex simulators** where analytic likelihoods don’t exist
