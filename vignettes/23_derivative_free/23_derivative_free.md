# Derivative-Free Optimization
Simon Frost
2026-12-13

- [Overview](#overview)
- [Exponential Decay with Unknown
  Rate](#exponential-decay-with-unknown-rate)
- [Nelder-Mead vs Adam Comparison](#nelder-mead-vs-adam-comparison)
  - [Recovered Function](#recovered-function)
  - [Trajectory Fit](#trajectory-fit)
- [Particle Swarm for Global Search](#particle-swarm-for-global-search)
- [Diagnostic Plots](#diagnostic-plots)
- [When to Use DerivativeFree](#when-to-use-derivativefree)

## Overview

The `DerivativeFreeSolver` uses gradient-free optimization (Nelder-Mead
or Particle Swarm) to fit partially specified models. This is a **robust
fallback** when gradient-based methods (LAML, Adam) struggle with:

- Stiff or chaotic dynamics that break autodiff
- Non-smooth objectives or discontinuous model behavior
- Poor initial conditions where gradient methods get stuck

The tradeoff is slower convergence — derivative-free methods need more
function evaluations — but they can explore the objective landscape more
broadly.

``` julia
using PartiallySpecifiedModels
using OrdinaryDiffEq
using Plots
using Random
Random.seed!(42)
```

    TaskLocalRNG()

## Exponential Decay with Unknown Rate

A simple model: $du/dt = -f(u)$ where $f(u) = 0.5u$ is unknown.

``` julia
function decay!(du, u, p, t)
    du[1] = -p.f(u[1])
end

sol_true = solve(ODEProblem(decay!, [5.0], (0.0, 10.0), (; f=x -> 0.5*x)),
                 Tsit5(); saveat=0.5)
t_data = collect(sol_true.t)
data_vals = [sol_true.u[i][1] + 0.05 * randn() for i in 1:length(t_data)]
data_matrix = reshape(max.(data_vals, 0.01), :, 1)
```

    21×1 Matrix{Float64}:
     5.039417780080215
     3.8500110179259948
     2.988963561695154
     2.325167455020758
     1.8042833200179555
     1.4288952108579633
     1.0699970727636061
     0.9004531983252086
     0.7486023017326832
     0.5092902184958958
     ⋮
     0.21926695332322432
     0.21534802822348156
     0.19860836555059358
     0.12404373603521508
     0.07684114721258992
     0.05261060443561173
     0.11401977466247491
     0.05610390589522047
     0.0437389105396208

## Nelder-Mead vs Adam Comparison

``` julia
uf = BSplineApproximator(:f, (0.01, 5.5), 8)

prob = PSMProblem(decay!, [5.0], (0.0, 10.0), [uf];
    data_times=t_data, data_values=Float64.(data_matrix),
    obs_to_state=[1], known_params=NamedTuple())

sol_nm = solve(prob, DerivativeFreeSolver(method=:nelder_mead, maxiters=5000, verbose=false))
sol_adam = solve(prob, AdamSolver(lr=0.01, maxiters=3000, verbose=false))
sol_laml = solve(prob, LAML(maxiters=50, verbose=false))
```

    PSMSolution((f = [-0.0019191910447027907, 0.38976836455688335, 0.7853959275718434, 1.1883552360833007, 1.597361443732627, 2.009919381974557, 2.4237973884158093, 2.8378492187563626]), 0.011840149632033682, 0.023012416910311948, 2.5358783939818332, [0.015200272944158261], [5.0; 3.868884343505084; … ; 0.05644803675924595; 0.04704807171520508;;], [5.039417780080215; 3.8500110179259948; … ; 0.05610390589522047; 0.0437389105396208;;], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0], Dict{Symbol, Any}(:f => DataInterpolations.CubicSpline{Vector{Float64}, Vector{Float64}, Vector{Float64}, DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}, Vector{Float64}, Vector{Float64}, Float64, FindFirstFunctions.SearchProperties{Float64}}([-0.0019191910447027907, 0.38976836455688335, 0.7853959275718434, 1.1883552360833007, 1.597361443732627, 2.009919381974557, 2.4237973884158093, 2.8378492187563626], [0.01, 0.7942857142857143, 1.5785714285714285, 2.362857142857143, 3.1471428571428572, 3.9314285714285715, 4.715714285714285, 5.5], Float64[], DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}(Float64[], Float64[]), [0.0, 0.7842857142857143, 0.7842857142857143, 0.7842857142857145, 0.7842857142857143, 0.7842857142857143, 0.7842857142857138, 0.7842857142857147], [0.0, 0.0061365818025747535, 0.013886265234050184, 0.009835478172242753, 0.005755977621700477, 0.001785778219151641, -2.255556309282405e-5, 0.0], DataInterpolations.ExtrapolationType.Linear, DataInterpolations.ExtrapolationType.Linear, FindFirstFunctions.Guesser{Vector{Float64}}([0.01, 0.7942857142857143, 1.5785714285714285, 2.362857142857143, 3.1471428571428572, 3.9314285714285715, 4.715714285714285, 5.5], Base.RefValue{Int64}(1), true), FindFirstFunctions.SearchProperties{Float64}(true, false, false, false, false, 0.0, 0.0), FindFirstFunctions.KIND_LINEAR_SCAN, false)), (V_beta = [0.06011430117346928 -0.0002890249004736552 … 0.016748180437930974 0.03331574744055022; -0.0002890249004736552 0.04057056804311234 … -0.07161288587691982 -0.10128042015583999; … ; 0.016748180437930974 -0.07161288587691982 … 1.2253134223561897 1.8216240417853555; 0.03331574744055022 -0.10128042015583999 … 1.8216240417853555 2.9617430801029334], sigma2 = 0.001246331528861428, converged = true, iterations = 10, reason = :converged_tol, laml_failures = 0, criterion = :working, laml = 61.95488851784643, stationarity = 2.8004932447108406e-8, smoothing_advanced = true, smoothing_fixed = false, solver = :LAML, smoothing_state = (beta = [-0.0019191910447027907, 0.38976836455688335, 0.7853959275718434, 1.1883552360833007, 1.597361443732627, 2.009919381974557, 2.4237973884158093, 2.8378492187563626], lambda = [0.015200272944158261], penalties = [[551.4393679148059 -1250.6362074888355 … 4.241841291652356 -0.7069735486087253; -1250.6362074888355 3387.8172449330127 … -25.451047749914135 4.241841291652352; … ; 4.2418412916523565 -25.45104774991414 … 3387.817244933013 -1250.636207488835; -0.7069735486087253 4.241841291652352 … -1250.636207488835 551.4393679148054]], offsets = [0], sizes = [8], ranks = [6], information = [12.325595741676695 8.070093810764057 … 0.05081908263096861 0.0009342985991403209; 8.070093810764057 11.869883621474385 … 0.19466033895330037 0.0002335237249309056; … ; 0.05081908263096861 0.19466033895330037 … 0.13355645388381834 -0.0012854943211765303; 0.0009342985991403209 0.0002335237249309056 … -0.0012854943211765303 2.515113313984705e-5], rss = 0.023012416910311948, residual_dof = 19, covariance_ridge = [2.070862464613585e-11, 6.336663042938244e-11, 7.502869081874712e-11, 7.553683157353012e-11, 7.514675446103708e-11, 7.344777305123633e-11, 5.1630303261791885e-11, 8.38305405559229e-12], coefficient_score = [-5.6839247870865695e-8, 2.0163975263890604e-7, -8.85319755214442e-8, 1.6631698866197467e-8, 5.898255050660554e-9, -1.523857949548013e-10, -1.850725840114864e-8, 1.3879880511808492e-10], names = (:f,), data_weights = [1.0; 1.0; … ; 1.0; 1.0;;], jac = :auto), ridge = false, final_parameter_step = 1.0701603898181286e-8, deferral_cap_hits = 0))

### Recovered Function

``` julia
f_nm = sol_nm.unknown_functions[:f]
f_adam = sol_adam.unknown_functions[:f]
f_laml = sol_laml.unknown_functions[:f]
u_grid = range(0.01, 5.5, length=100)
f_true(u) = 0.5 * u

p1 = plot(u_grid, f_true.(u_grid), label="True f(u)", lw=2, color=:black,
          xlabel="u", ylabel="f(u)", title="Decay Rate Recovery")
plot!(p1, u_grid, [f_nm(x) for x in u_grid], label="NelderMead (loss=$(round(sol_nm.data_loss, digits=3)))", lw=2)
plot!(p1, u_grid, [f_adam(x) for x in u_grid], label="Adam (loss=$(round(sol_adam.data_loss, digits=3)))", lw=2, ls=:dash)
plot!(p1, u_grid, [f_laml(x) for x in u_grid], label="LAML (loss=$(round(sol_laml.data_loss, digits=3)))", lw=2, ls=:dot)
p1
```

![](23_derivative_free_files/figure-commonmark/cell-5-output-1.svg)

### Trajectory Fit

``` julia
p2 = plot(t_data, data_matrix[:, 1], seriestype=:scatter, label="Data",
          xlabel="Time", ylabel="u", title="Trajectory", ms=4, alpha=0.6)
plot!(p2, t_data, sol_nm.fitted_values[:, 1], label="NelderMead", lw=2)
plot!(p2, t_data, sol_adam.fitted_values[:, 1], label="Adam", lw=2, ls=:dash)
plot!(p2, t_data, sol_laml.fitted_values[:, 1], label="LAML", lw=2, ls=:dot)
p2
```

![](23_derivative_free_files/figure-commonmark/cell-6-output-1.svg)

## Particle Swarm for Global Search

Particle swarm optimization searches globally across a bounded box
around the initial parameters rather than shrinking a local simplex. On
multimodal or rough objectives this can help escape local minima, though
within a fixed evaluation budget on a smooth unimodal problem like
exponential decay it typically converges less tightly than Nelder-Mead:

``` julia
sol_ps = solve(prob, DerivativeFreeSolver(method=:particle_swarm, maxiters=5000,
                                           n_particles=20, verbose=false))
f_ps = sol_ps.unknown_functions[:f]
println("NelderMead: loss=$(round(sol_nm.data_loss, digits=4)), f(3)=$(round(f_nm(3.0), digits=3))")
println("ParticleSwarm: loss=$(round(sol_ps.data_loss, digits=4)), f(3)=$(round(f_ps(3.0), digits=3))")
println("True: f(3)=$(round(f_true(3.0), digits=3))")
```

    NelderMead: loss=0.0248, f(3)=1.519
    ParticleSwarm: loss=0.8777, f(3)=1.252
    True: f(3)=1.5

As the losses above show, Nelder-Mead achieves a much tighter local fit
(`loss ≈ 0.025`, `f(3) ≈ 1.52` vs true `1.5`) than Particle Swarm
(`loss ≈ 0.88`, `f(3) ≈ 1.25`) in the same 5,000-iteration budget. In
practice, Particle Swarm is best used for coarse global exploration (or
to generate starting values for local refinement with Nelder-Mead or
`LAML`), whereas Nelder-Mead is preferred when refining a smooth local
basin.

## Diagnostic Plots

A standard 4-panel diagnostic display assesses residual behaviour. The
QQ plot checks normality of standardized residuals, “Residuals vs
Fitted” detects systematic patterns, the histogram visualises the
residual distribution, and “Observed vs Fitted” checks overall
calibration.

``` julia
diag = psm_appraise(sol_nm)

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

![](23_derivative_free_files/figure-commonmark/cell-8-output-1.svg)

    Durbin-Watson: 2.031

## When to Use DerivativeFree

- **Robustness**: Works when autodiff fails (stiff systems,
  discontinuities)
- **Local vs global search**: Use `:nelder_mead` for tighter local
  convergence on smooth problems; use `:particle_swarm` for broad global
  exploration when local minima are suspected (ideally followed by local
  refinement)
- **No gradients needed**: Useful for complex models where ForwardDiff
  is prohibitively expensive
- **Tradeoff**: Slower convergence — needs 5-10× more function
  evaluations than gradient methods
- Best for **low-dimensional** parameter spaces (\< 50 parameters)
