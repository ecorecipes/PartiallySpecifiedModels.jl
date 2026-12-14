# Recovering Functional Responses: The Rosenzweig-MacArthur Model
Simon Frost
2026-12-13

- [Overview](#overview)
- [Setup](#setup)
- [The Consumer–Resource Model](#the-consumerresource-model)
  - [Visualise the true functional
    response](#visualise-the-true-functional-response)
  - [Generate data](#generate-data)
- [Define the PSM](#define-the-psm)
- [Fit with LAML](#fit-with-laml)
  - [Fitted trajectories](#fitted-trajectories)
  - [Recovered functional response](#recovered-functional-response)
- [Comparison Across Solvers](#comparison-across-solvers)
- [Ecological Interpretation](#ecological-interpretation)
- [Diagnostic Plots](#diagnostic-plots)
- [Phase Portrait](#phase-portrait)

## Overview

A central question in ecology is: **what is the functional form of
predator–prey interactions?** The **functional response** — how
per-capita prey consumption varies with prey density — determines the
stability, oscillations, and persistence of ecological communities.
Classical forms include:

- **Type I** (linear): $f(R) = aR$
- **Type II** (saturating): $f(R) = \frac{aR}{1 + ahR}$ (Holling disc
  equation)
- **Type III** (sigmoidal): $f(R) = \frac{aR^2}{1 + ahR^2}$

In practice, the true functional form is rarely known. **Partially
specified models** let us estimate $f(R)$ nonparametrically from
population time series data, without assuming a specific mathematical
form.

This vignette demonstrates how to recover a saturating functional
response from a two-species consumer–resource system using
`PartiallySpecifiedModels.jl`.

## Setup

``` julia
using PartiallySpecifiedModels
using PartiallySpecifiedModels: solve
using OrdinaryDiffEq
using Plots
using Random
Random.seed!(42)
```

    TaskLocalRNG()

## The Consumer–Resource Model

Consider a consumer ($C$) feeding on a resource ($R$) with continuous
replenishment (e.g., a chemostat or open ecosystem):

$$
\begin{aligned}
\frac{dR}{dt} &= a(R_0 - R) - f(R) \cdot C \\
\frac{dC}{dt} &= \varepsilon \cdot f(R) \cdot C - d \cdot C
\end{aligned}
$$

where:

- $a$ = resource turnover rate
- $R_0$ = resource supply concentration
- $f(R)$ = **functional response** (unknown)
- $\varepsilon$ = conversion efficiency
- $d$ = consumer death rate

The true functional response is **Holling Type II**:
$f(R) = \frac{v_{\max} R}{K_m + R} = \frac{2R}{5 + R}$.

### Visualise the true functional response

``` julia
R_grid = range(0, 25, length=200)
f_true = [2.0 * R / (5.0 + R) for R in R_grid]

plot(R_grid, f_true, lw=3, color=:black,
     xlabel="Resource density R", ylabel="Per-capita consumption f(R)",
     title="True functional response (Holling Type II)",
     label="f(R) = 2R/(5+R)", legend=:bottomright)
hline!([2.0], ls=:dot, color=:gray, label="vmax = 2.0")
vline!([5.0], ls=:dot, color=:gray, label="Km = 5.0")
```

![](08_rosenzweig_macarthur_files/figure-commonmark/cell-3-output-1.svg)

### Generate data

``` julia
function cr_true!(du, u, p, t)
    R, C = u
    f = 2.0 * R / (5.0 + R)
    du[1] = 0.5 * (20.0 - R) - f * C
    du[2] = 0.4 * f * C - 0.3 * C
end

u0 = [20.0, 2.0]
tspan = (0.0, 30.0)
prob_ode = ODEProblem(cr_true!, u0, tspan)
sol_ode = OrdinaryDiffEq.solve(prob_ode, Tsit5(), saveat=0.5)

data_t = sol_ode.t
σ_R, σ_C = 0.5, 0.3
data = max.(hcat(sol_ode[1,:], sol_ode[2,:]) .+
            hcat(σ_R .* randn(length(data_t)), σ_C .* randn(length(data_t))), 0.01)

p1 = plot(sol_ode.t, sol_ode[1,:], label="True R", lw=2, color=:green, ls=:dash)
scatter!(p1, data_t, data[:, 1], label="R (obs)", ms=3, alpha=0.6, color=:green)
p2 = plot(sol_ode.t, sol_ode[2,:], label="True C", lw=2, color=:orange, ls=:dash)
scatter!(p2, data_t, data[:, 2], label="C (obs)", ms=3, alpha=0.6, color=:orange)
plot(p1, p2, layout=(1, 2), size=(800, 350),
     xlabel="Time", ylabel="Density", title=["Resource" "Consumer"])
```

![](08_rosenzweig_macarthur_files/figure-commonmark/cell-4-output-1.svg)

## Define the PSM

The functional response $f(R)$ is left unspecified and modelled with a
B-spline:

``` julia
function consumer_resource!(du, u, p, t)
    R, C = u
    fR = p.f(max(R, 0.01))
    du[1] = 0.5 * (20.0 - R) - max(fR, 0.0) * C
    du[2] = 0.4 * max(fR, 0.0) * C - 0.3 * C
end

approx_f = BSplineApproximator(:f, (0.0, 22.0), 8; initial=1.0)

prob = PSMProblem(consumer_resource!, u0, tspan, [approx_f];
    data_times=data_t, data_values=data,
    obs_to_state=[1, 2],
    known_params=(a=0.5, R0=20.0, ε=0.4, d=0.3),
    solver=Tsit5())
```

    PSMProblem{typeof(consumer_resource!), Vector{Float64}, GaussianLikelihood, Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}}(consumer_resource!, [20.0, 2.0], (0.0, 30.0), BSplineApproximator[BSplineApproximator(:f, (0.0, 22.0), 8, PartiallySpecifiedModels.var"#6#7"{Float64}(1.0))], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  25.5, 26.0, 26.5, 27.0, 27.5, 28.0, 28.5, 29.0, 29.5, 30.0], [19.81832125927411 1.9844056499497738; 18.59217322955963 2.5007756990768337; … ; 3.0544691681141294 10.889505761680248; 2.5190470640324962 11.279979969880186], [1.0 1.0; 1.0 1.0; … ; 1.0 1.0; 1.0 1.0], [1, 2], (a = 0.5, R0 = 20.0, ε = 0.4, d = 0.3), GaussianLikelihood(), Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), Dict{Symbol, Any}(), false, Float64[], nothing, nothing, Int64[])

## Fit with LAML

``` julia
sol = solve(prob, LAML(maxiters=100, verbose=true))
println("Data loss (SS): ", round(sol.data_loss, digits=2))
println("EDF: ", round(sol.edf, digits=2))
```

    IRLS+LAML: 8 params, 122 data, 1 smooth terms
    Initial θ: [3.658e-5]
    Iter 0: obj=2237.2, SS=4474.34, θ=[3.66e-5], step=init
    Iter 1: obj=1987.81, SS=3975.58, θ=[3.66e-5], step=accept_new
    Iter 2: obj=1618.95, SS=3237.61, θ=[3.66e-5], step=accept_new
    Iter 3: obj=1239.75, SS=2479.35, θ=[3.66e-5], step=accept_new
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=1.758e-01 λ = [1.136e-5]
    LAML-FS iter 2: σ̂²=1.597e-01 λ = [7.314e-6]
    LAML-FS iter 3: σ̂²=1.571e-01 λ = [6.696e-6]
    LAML-FS iter 4: σ̂²=1.566e-01 λ = [6.593e-6]
    LAML-FS iter 5: σ̂²=1.565e-01 λ = [6.576e-6]
    LAML-FS iter 10: σ̂²=1.565e-01 λ = [6.573e-6]
    LAML-FS converged at iteration 10
    LAML-Newton iter 1: V=9.872961e+01 |grad|=1.126e-07
    Iter 4: obj=35.895, SS=71.6617, θ=[6.57e-6], step=prefer_old (deferred 1)
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=4.175e-01 λ = [7.976e-6]
    LAML-FS iter 2: σ̂²=2.880e-01 λ = [1.312e-6]
    LAML-FS iter 3: σ̂²=2.081e-01 λ = [3.976e-7]
    LAML-FS iter 4: σ̂²=1.783e-01 λ = [1.533e-7]
    LAML-FS iter 5: σ̂²=1.615e-01 λ = [8.537e-8]
    LAML-FS iter 10: σ̂²=1.521e-01 λ = [6.268e-8]
    LAML-FS iter 15: σ̂²=1.521e-01 λ = [6.266e-8]
    LAML-FS converged at iteration 15
    LAML-Newton iter 1: V=8.398347e+01 |grad|=5.005e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=1.710e-01 λ = [1.839e-5]
    LAML-FS iter 2: σ̂²=1.590e-01 λ = [1.025e-5]
    LAML-FS iter 3: σ̂²=1.529e-01 λ = [7.206e-6]
    LAML-FS iter 4: σ̂²=1.498e-01 λ = [6.033e-6]
    LAML-FS iter 5: σ̂²=1.485e-01 λ = [5.582e-6]
    LAML-FS iter 10: σ̂²=1.476e-01 λ = [5.303e-6]
    LAML-FS iter 17: σ̂²=1.476e-01 λ = [5.301e-6]
    LAML-FS converged at iteration 17
    LAML-Newton iter 1: V=9.459097e+01 |grad|=8.899e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=1.571e-01 λ = [8.554e-5]
    LAML-FS iter 2: σ̂²=1.596e-01 λ = [0.0001031]
    LAML-FS iter 3: σ̂²=1.605e-01 λ = [0.0001085]
    LAML-FS iter 4: σ̂²=1.608e-01 λ = [0.00011]
    LAML-FS iter 5: σ̂²=1.609e-01 λ = [0.0001104]
    LAML-FS iter 10: σ̂²=1.609e-01 λ = [0.0001105]
    LAML-FS iter 12: σ̂²=1.609e-01 λ = [0.0001105]
    LAML-FS converged at iteration 12
    LAML-Newton iter 1: V=9.499213e+01 |grad|=1.638e-07
    LAML init: ρ = [-9.11]
    LAML-FS iter 1: σ̂²=1.629e-01 λ = [0.0001305]
    LAML-FS iter 2: σ̂²=1.638e-01 λ = [0.0001468]
    LAML-FS iter 3: σ̂²=1.644e-01 λ = [0.0001599]
    LAML-FS iter 4: σ̂²=1.648e-01 λ = [0.0001702]
    LAML-FS iter 5: σ̂²=1.652e-01 λ = [0.0001781]
    LAML-FS iter 10: σ̂²=1.659e-01 λ = [0.0001962]
    LAML-FS iter 20: σ̂²=1.661e-01 λ = [0.0002007]
    LAML-FS iter 30: σ̂²=1.661e-01 λ = [0.0002009]
    LAML-Newton iter 1: V=9.334937e+01 |grad|=1.953e-05
    LAML-Newton iter 2: V=9.334937e+01 |grad|=1.066e-10
    LAML init: ρ = [-8.513]
    LAML-FS iter 1: σ̂²=1.754e-01 λ = [0.0003007]
    LAML-FS iter 2: σ̂²=1.773e-01 λ = [0.0003688]
    LAML-FS iter 3: σ̂²=1.783e-01 λ = [0.0004174]
    LAML-FS iter 4: σ̂²=1.790e-01 λ = [0.000453]
    LAML-FS iter 5: σ̂²=1.795e-01 λ = [0.0004797]
    LAML-FS iter 10: σ̂²=1.804e-01 λ = [0.0005448]
    LAML-FS iter 20: σ̂²=1.808e-01 λ = [0.0005707]
    LAML-FS iter 30: σ̂²=1.808e-01 λ = [0.0005735]
    LAML-Newton iter 1: V=8.412658e+01 |grad|=2.251e-04
    LAML-Newton iter 2: V=8.412658e+01 |grad|=1.347e-07
    LAML init: ρ = [-7.463]
    LAML-FS iter 1: σ̂²=1.319e-01 λ = [0.003139]
    LAML-FS iter 2: σ̂²=1.334e-01 λ = [0.01202]
    LAML-FS iter 3: σ̂²=1.348e-01 λ = [0.02629]
    LAML-FS iter 4: σ̂²=1.360e-01 λ = [0.02987]
    LAML-FS iter 5: σ̂²=1.363e-01 λ = [0.03012]
    LAML-FS iter 9: σ̂²=1.363e-01 λ = [0.03014]
    LAML-FS converged at iteration 9
    LAML-Newton iter 1: V=1.100962e+02 |grad|=4.545e-09
    Iter 10: obj=8.83859, SS=17.4184, θ=[0.0301], step=accept_new
    LAML init: ρ = [-3.502]
    LAML-FS iter 1: σ̂²=1.381e-01 λ = [0.03138]
    LAML-FS iter 2: σ̂²=1.382e-01 λ = [0.03132]
    LAML-FS iter 3: σ̂²=1.382e-01 λ = [0.03132]
    LAML-FS iter 4: σ̂²=1.382e-01 λ = [0.03132]
    LAML-FS iter 5: σ̂²=1.382e-01 λ = [0.03132]
    LAML-FS converged at iteration 5
    LAML-Newton iter 1: V=1.098093e+02 |grad|=1.055e-08
    LAML init: ρ = [-3.463]
    LAML-FS iter 1: σ̂²=1.382e-01 λ = [0.0316]
    LAML-FS iter 2: σ̂²=1.382e-01 λ = [0.03158]
    LAML-FS iter 3: σ̂²=1.382e-01 λ = [0.03158]
    LAML-FS iter 4: σ̂²=1.382e-01 λ = [0.03158]
    LAML-FS iter 5: σ̂²=1.382e-01 λ = [0.03158]
    LAML-FS converged at iteration 5
    LAML-Newton iter 1: V=1.098404e+02 |grad|=7.754e-09
    LAML init: ρ = [-3.463]
    LAML-FS iter 1: σ̂²=1.382e-01 λ = [0.03161]
    LAML-FS iter 2: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS iter 3: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS iter 4: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS iter 5: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS converged at iteration 5
    LAML-Newton iter 1: V=1.098453e+02 |grad|=8.655e-09
    LAML init: ρ = [-3.463]
    LAML-FS iter 1: σ̂²=1.382e-01 λ = [0.03161]
    LAML-FS iter 2: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS iter 3: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS iter 4: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS iter 5: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS converged at iteration 5
    LAML-Newton iter 1: V=1.098475e+02 |grad|=8.579e-09
    LAML init: ρ = [-3.455]
    LAML-FS iter 1: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS iter 2: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS iter 3: σ̂²=1.382e-01 λ = [0.03159]
    LAML-FS converged at iteration 3
    LAML-Newton iter 1: V=1.098477e+02 |grad|=7.661e-09
    Converged at iter 15 (objective stable)

    Final: data_loss = 16.3205, penalty = 0.26861, EDF = 3.94
    Final θ: [0.03159]
    Data loss (SS): 16.32
    EDF: 3.94

### Fitted trajectories

``` julia
p1 = plot(sol_ode.t, sol_ode[1,:], label="True", lw=2, color=:black, ls=:dash,
          xlabel="Time", ylabel="R", title="Resource")
scatter!(p1, data_t, data[:, 1], label="Data", ms=3, alpha=0.5, color=:gray)
plot!(p1, data_t, sol.fitted_values[:, 1], label="LAML fit", lw=2, color=:green)

p2 = plot(sol_ode.t, sol_ode[2,:], label="True", lw=2, color=:black, ls=:dash,
          xlabel="Time", ylabel="C", title="Consumer")
scatter!(p2, data_t, data[:, 2], label="Data", ms=3, alpha=0.5, color=:gray)
plot!(p2, data_t, sol.fitted_values[:, 2], label="LAML fit", lw=2, color=:orange)

plot(p1, p2, layout=(1, 2), size=(800, 350))
```

![](08_rosenzweig_macarthur_files/figure-commonmark/cell-7-output-1.svg)

### Recovered functional response

The key result: we recover the shape of the Holling Type II functional
response **without assuming any parametric form**:

``` julia
R_eval = range(1.0, 20.0, length=100)
f_true_vals = [2.0 * R / (5.0 + R) for R in R_eval]
f_est = [sol.unknown_functions[:f](R) for R in R_eval]

plot(R_eval, f_true_vals, label="True f(R) = 2R/(5+R)", lw=3, color=:black, ls=:dash,
     xlabel="Resource density R", ylabel="Functional response f(R)",
     title="Recovered functional response", legend=:bottomright)
plot!(R_eval, f_est, label="PSM estimate", lw=2, color=:blue)
hline!([2.0], ls=:dot, color=:gray, alpha=0.5, label="Asymptote (vmax)")
```

![](08_rosenzweig_macarthur_files/figure-commonmark/cell-8-output-1.svg)

The PSM correctly recovers:

1.  **Near-linear increase** at low R (the “attack rate” region)
2.  **Saturation** at high R (the “handling time” limitation)
3.  **No assumption** about the Type II form was needed

## Comparison Across Solvers

``` julia
sol_coll = solve(prob, CollocationLAML(maxiters=50, verbose=false, n_continuation=6))
sol_rodeo = solve(prob, RodeoSolver(n_steps=200, n_deriv=3, maxiters=200, verbose=false))

p_compare = plot(R_eval, f_true_vals, label="True", lw=3, color=:black, ls=:dash,
                 xlabel="Resource density R", ylabel="f(R)",
                 title="Functional response: solver comparison")
plot!(p_compare, R_eval, f_est, label="LAML", lw=2, color=:blue)
plot!(p_compare, R_eval, [sol_coll.unknown_functions[:f](R) for R in R_eval],
      label="CollocationLAML", lw=2, color=:red)
plot!(p_compare, R_eval, [sol_rodeo.unknown_functions[:f](R) for R in R_eval],
      label="RodeoSolver", lw=2, color=:green)
p_compare
```

![](08_rosenzweig_macarthur_files/figure-commonmark/cell-9-output-1.svg)

## Ecological Interpretation

The nonparametric estimate of $f(R)$ allows biologists to:

1.  **Test functional response hypotheses** — Does the estimated curve
    match Type I, II, or III?
2.  **Detect departures** from classical forms — e.g., a Type II that
    starts declining at very high densities (interference)
3.  **Predict dynamics** under novel conditions — the fitted PSM can be
    simulated forward

This is fundamentally different from fitting parametric models (e.g.,
assuming Holling Type II and estimating $a$ and $h$), because the PSM
approach makes no assumption about the functional form and lets the data
speak.

## Diagnostic Plots

A standard 4-panel diagnostic display assesses residual behaviour for
the consumer–resource fit.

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

![](08_rosenzweig_macarthur_files/figure-commonmark/cell-10-output-1.svg)

    Durbin-Watson: 1.377, 1.826

## Phase Portrait

``` julia
plot(sol_ode[1,:], sol_ode[2,:], label="True trajectory", lw=2, color=:black, ls=:dash,
     xlabel="Resource R", ylabel="Consumer C",
     title="Phase portrait")
plot!(sol.fitted_values[:, 1], sol.fitted_values[:, 2], label="PSM fit", lw=2, color=:blue)
scatter!([u0[1]], [u0[2]], label="Start", ms=8, color=:red, marker=:star5)
```

![](08_rosenzweig_macarthur_files/figure-commonmark/cell-12-output-1.svg)
