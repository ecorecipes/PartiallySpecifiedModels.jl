# GCV Smoothing Parameter Selection
Simon Frost
2026-12-13

- [Overview](#overview)
- [Logistic Growth with Unknown Per-Capita
  Rate](#logistic-growth-with-unknown-per-capita-rate)
- [GCV vs LAML Comparison](#gcv-vs-laml-comparison)
  - [Trajectory Fit](#trajectory-fit)
  - [Recovered Unknown Function](#recovered-unknown-function)
  - [Summary](#summary)
- [Effect of GCV Inflation Factor γ](#effect-of-gcv-inflation-factor-γ)
- [Diagnostic Plots](#diagnostic-plots)
- [When to Use GCV vs LAML](#when-to-use-gcv-vs-laml)

## Overview

The `GCVSolver` uses **Generalized Cross-Validation** (GCV) for
automatic smoothing parameter selection — a simpler alternative to LAML
(Laplace Approximate Marginal Likelihood). While LAML uses a Laplace
approximation to the marginal likelihood with Fellner-Schall updates,
GCV minimizes a leave-one-out cross-validation score:

$$\text{GCV}(\lambda) = \frac{n \| W^{1/2}(z - J\hat\beta) \|^2}{(n - \gamma \cdot \text{tr}(A))^2}$$

where $A = J(J'WJ + S^\lambda)^{-1}J'W$ is the hat matrix and
$\gamma \geq 1$ is an inflation factor that guards against
under-smoothing (default 1.4).

``` julia
using PartiallySpecifiedModels
using OrdinaryDiffEq
using Plots
using Random
Random.seed!(42)
```

    TaskLocalRNG()

## Logistic Growth with Unknown Per-Capita Rate

We model logistic growth $dN/dt = r(N) \cdot N$ where
$r(N) = 0.5(1 - N/10)$ is unknown.

``` julia
r_true(N) = 0.5 * (1.0 - N / 10.0)

function logistic!(du, u, p, t)
    N = u[1]
    du[1] = p.r(N) * N
end

sol_true = solve(ODEProblem(logistic!, [1.0], (0.0, 15.0), (; r=r_true)),
                 Tsit5(); saveat=0.5)
t_data = collect(sol_true.t)
data_N = [sol_true.u[i][1] + 0.1 * randn() for i in 1:length(t_data)]
data_matrix = reshape(max.(data_N, 0.01), :, 1)
```

    31×1 Matrix{Float64}:
      1.0788355601604291
      1.1605772282016233
      1.4609018803046874
      1.830964168555268
      2.2494751109754167
      2.7871779049759144
      3.232988782145512
      3.9633895011880194
      4.652430282861131
      5.0964616704520385
      ⋮
      9.674117688772498
      9.568487749761156
      9.803623047868273
      9.768192642939432
      9.931372584493301
     10.029457191674402
      9.852147135390531
      9.835900079757396
     10.031178231752104

## GCV vs LAML Comparison

``` julia
uf = BSplineApproximator(:r, (0.0, 12.0), 8; initial=x -> 0.3)

prob = PSMProblem(logistic!, [1.0], (0.0, 15.0), [uf];
    data_times=t_data, data_values=Float64.(data_matrix),
    obs_to_state=[1], known_params=NamedTuple())

sol_gcv = solve(prob, GCVSolver(maxiters=100, gamma=1.4, verbose=false))
sol_laml = solve(prob, LAML(maxiters=100, verbose=false))
```

    PSMSolution((r = [0.5003540495407321, 0.41467795065385477, 0.32900185121575304, 0.24332574989611816, 0.157649646259616, 0.07197353960754878, -0.013702569355129745, -0.09937867856452372]), 0.0998884227856194, 0.19977688728020845, 1.9999975934712333, [727708.8153343633], [1.0; 1.2487962855561061; … ; 9.948200666165535; 9.962151017263135;;], [1.0788355601604291; 1.1605772282016233; … ; 9.835900079757396; 10.031178231752104;;], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0], Dict{Symbol, Any}(:r => DataInterpolations.CubicSpline{Vector{Float64}, Vector{Float64}, Vector{Float64}, DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}, Vector{Float64}, Vector{Float64}, Float64, FindFirstFunctions.SearchProperties{Float64}}([0.5003540495407321, 0.41467795065385477, 0.32900185121575304, 0.24332574989611816, 0.157649646259616, 0.07197353960754878, -0.013702569355129745, -0.09937867856452372], [0.0, 1.7142857142857142, 3.4285714285714284, 5.142857142857143, 6.857142857142857, 8.571428571428571, 10.285714285714286, 12.0], Float64[], DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}(Float64[], Float64[]), [0.0, 1.7142857142857142, 1.7142857142857142, 1.7142857142857149, 1.7142857142857135, 1.7142857142857144, 1.7142857142857153, 1.7142857142857135], [0.0, -9.133241666521555e-11, -7.600866860414213e-10, -7.097842920607014e-10, -1.131047015162103e-9, -9.228061972355247e-10, 1.0477381925972338e-10, 0.0], DataInterpolations.ExtrapolationType.Linear, DataInterpolations.ExtrapolationType.Linear, FindFirstFunctions.Guesser{Vector{Float64}}([0.0, 1.7142857142857142, 3.4285714285714284, 5.142857142857143, 6.857142857142857, 8.571428571428571, 10.285714285714286, 12.0], Base.RefValue{Int64}(1), true), FindFirstFunctions.SearchProperties{Float64}(true, false, false, false, false, 0.0, 0.0), FindFirstFunctions.KIND_LINEAR_SCAN, false)), (V_beta = [0.0009746919291975458 0.0007534244617945482 … -0.000352846965976496 -0.0005740938511338753; 0.0007534244617945482 0.000587559871953944 … -0.00024174005885486198 -0.0004075961518411396; … ; -0.000352846965976496 -0.00024174005885486198 … 0.00031380335787760735 0.0004249150913434294; -0.0005740938511338753 -0.0004075961518411396 … 0.0004249150913434294 0.0005914282341649434], sigma2 = 0.006888857610412911, converged = true, iterations = 10, reason = :converged_tol, laml_failures = 0, criterion = :working, laml = 65.53420207164346, stationarity = 5.17857211039067e-7, smoothing_advanced = true, smoothing_fixed = false, solver = :LAML, smoothing_state = (beta = [0.5003540495407321, 0.41467795065385477, 0.32900185121575304, 0.24332574989611816, 0.157649646259616, 0.07197353960754878, -0.013702569355129745, -0.09937867856452372], lambda = [727708.8153343633], penalties = [[551.4393679148059 -1250.6362074888355 … 4.241841291652356 -0.7069735486087253; -1250.6362074888355 3387.8172449330127 … -25.451047749914135 4.241841291652352; … ; 4.2418412916523565 -25.45104774991414 … 3387.817244933013 -1250.636207488835; -0.7069735486087253 4.241841291652352 … -1250.636207488835 551.4393679148054]], offsets = [0], sizes = [8], ranks = [6], information = [0.9882729112988909 18.845046669839135 … 1.7090498697441214 -0.1883427473883373; 18.845046669839135 409.81145373263104 … 54.2215255218889 -5.836325929847219; … ; 1.7090498697441214 54.2215255218889 … 1567.661412656483 -150.15938764715756; -0.1883427473883373 -5.836325929847219 … -150.15938764715756 14.71942494947163], rss = 0.19977688728020845, residual_dof = 29, covariance_ridge = [0.00040128729014328636, 0.002465344883691983, 0.0035025180356817046, 0.003576601822544442, 0.003576601959170582, 0.0035025194033562823, 0.0024653460415419424, 0.0004012873038744381], coefficient_score = [-0.0002926093688465775, 0.00037513826349633295, -0.0018232289270787572, -0.003156035310614591, -0.002155911917963993, 0.00025328899094390067, 0.00218860858195824, -0.0005971216476880897], names = (:r,), data_weights = [1.0; 1.0; … ; 1.0; 1.0;;], jac = :auto), ridge = false, final_parameter_step = 4.046339511944445e-6, deferral_cap_hits = 0))

### Trajectory Fit

``` julia
p1 = plot(t_data, data_matrix[:, 1], seriestype=:scatter, label="Data",
          xlabel="Time", ylabel="N", title="Trajectory Comparison", ms=3, alpha=0.6)
plot!(p1, t_data, sol_gcv.fitted_values[:, 1], label="GCV (loss=$(round(sol_gcv.data_loss, digits=2)))", lw=2)
plot!(p1, t_data, sol_laml.fitted_values[:, 1], label="LAML (loss=$(round(sol_laml.data_loss, digits=2)))", lw=2, ls=:dash)
p1
```

![](21_gcv_files/figure-commonmark/cell-5-output-1.svg)

### Recovered Unknown Function

``` julia
r_gcv = sol_gcv.unknown_functions[:r]
r_laml = sol_laml.unknown_functions[:r]
N_grid = range(0.0, 12.0, length=100)

p2 = plot(N_grid, r_true.(N_grid), label="True r(N)", lw=2, color=:black,
          xlabel="N", ylabel="r(N)", title="Per-Capita Growth Rate")
plot!(p2, N_grid, [r_gcv(n) for n in N_grid], label="GCV (edf=$(round(sol_gcv.edf, digits=1)))", lw=2)
plot!(p2, N_grid, [r_laml(n) for n in N_grid], label="LAML (edf=$(round(sol_laml.edf, digits=1)))", lw=2, ls=:dash)
p2
```

![](21_gcv_files/figure-commonmark/cell-6-output-1.svg)

### Summary

``` julia
println("GCV:  data_loss=$(round(sol_gcv.data_loss, digits=3)), edf=$(round(sol_gcv.edf, digits=1)), " *
        "r(5)=$(round(r_gcv(5.0), digits=3)) (true=$(round(r_true(5.0), digits=3)))")
println("LAML: data_loss=$(round(sol_laml.data_loss, digits=3)), edf=$(round(sol_laml.edf, digits=1)), " *
        "r(5)=$(round(r_laml(5.0), digits=3)) (true=$(round(r_true(5.0), digits=3)))")
```

    GCV:  data_loss=0.2, edf=2.0, r(5)=0.25 (true=0.25)
    LAML: data_loss=0.2, edf=2.0, r(5)=0.25 (true=0.25)

## Effect of GCV Inflation Factor γ

The inflation factor $\gamma$ controls the bias-variance tradeoff.
$\gamma = 1$ is standard GCV; $\gamma > 1$ penalizes model complexity
more, producing smoother fits.

``` julia
gammas = [1.0, 1.4, 2.0]
p3 = plot(N_grid, r_true.(N_grid), label="True", lw=2, color=:black,
          xlabel="N", ylabel="r(N)", title="Effect of γ on Smoothing")
for γ in gammas
    sol_g = solve(prob, GCVSolver(maxiters=100, gamma=γ, verbose=false))
    r_g = sol_g.unknown_functions[:r]
    plot!(p3, N_grid, [r_g(n) for n in N_grid],
          label="γ=$(γ) (edf=$(round(sol_g.edf, digits=1)))", lw=2)
end
p3
```

![](21_gcv_files/figure-commonmark/cell-8-output-1.svg)

## Diagnostic Plots

A standard 4-panel diagnostic display assesses residual behaviour. The
QQ plot checks normality of standardized residuals, “Residuals vs
Fitted” detects systematic patterns, the histogram visualises the
residual distribution, and “Observed vs Fitted” checks overall
calibration.

``` julia
diag = psm_appraise(sol_gcv)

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

![](21_gcv_files/figure-commonmark/cell-9-output-1.svg)

    Durbin-Watson: 1.963

## When to Use GCV vs LAML

| Criterion | GCV | LAML |
|----|----|----|
| **Speed** | Faster (no Hessian computation) | Slower (Fellner-Schall + Newton) |
| **Simplicity** | Simpler (grid + golden section, then per-block coordinate descent) | More complex (Fellner–Schall + Newton) |
| **Abundant data** | Works well | Works well |
| **Sparse data** | Tends to undersmooth | Better (marginal likelihood is more robust) |
| **Non-Gaussian** | Not recommended | Supported (Poisson, NegBin, etc.) |
| **Multiple smooth terms** | Independent λ per penalty block (coordinate descent from the shared-λ optimum) | Independent λ per term |
| **Model selection** | GCV score is comparable across models | LAML value is an approximate marginal likelihood |

**Recommendation**: Use LAML as the default. GCV is useful as a fast
initial estimate or when you want to cross-check LAML’s smoothing
parameter selection. The `gamma` inflation factor (default 1.4) guards
against GCV’s known tendency to undersmooth — increase it if the fit
looks too wiggly.
