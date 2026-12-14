# Matérn SPDE Approximator
Simon Frost
2026-12-13

- [Overview](#overview)
- [Logistic Growth with Unknown Growth
  Rate](#logistic-growth-with-unknown-growth-rate)
  - [Observed Data](#observed-data)
- [Fitting with SPDE vs B-Spline](#fitting-with-spde-vs-b-spline)
  - [Recovered Growth Rate](#recovered-growth-rate)
  - [Fitted Trajectories](#fitted-trajectories)
- [Effect of Smoothness Parameter
  $\nu$](#effect-of-smoothness-parameter-nu)
- [Effect of Range Parameter $\rho$](#effect-of-range-parameter-rho)
- [Lotka-Volterra with SPDE](#lotka-volterra-with-spde)
  - [Functional Response Recovery](#functional-response-recovery)
  - [Fitted Trajectories](#fitted-trajectories-1)
- [Comparison Table](#comparison-table)
- [Profile Range Optimization](#profile-range-optimization)
- [Diagnostic Plots](#diagnostic-plots)
- [When to Use SPDEApproximator](#when-to-use-spdeapproximator)
- [References](#references)

## Overview

The `SPDEApproximator` represents unknown functions using a **Matérn
SPDE penalty** derived from the stochastic partial differential equation
(Lindgren et al. 2011):

$$(\kappa^2 - \Delta)^{\alpha/2} \, \tau \, u(x) = \mathcal{W}(x)$$

where $\mathcal{W}$ is Gaussian white noise. This gives a smoothing
penalty equivalent to placing a **Matérn Gaussian process prior** on the
unknown function, but computed via sparse finite element matrices rather
than dense covariance matrices.

The key parameters are:

- **Smoothness** $\nu$: controls differentiability ($\nu = 0.5$: rough,
  $\nu = 1.5$: moderate, $\nu = 2.5$: smooth)
- **Range** $\rho = \sqrt{8\nu}/\kappa$: the correlation length — how
  far apart inputs must be before function values become approximately
  uncorrelated

Unlike the B-spline penalty ($\int f''(x)^2 \, dx$), the Matérn SPDE
penalty has a **physically interpretable range parameter** and offers
control over smoothness class.

``` julia
using PartiallySpecifiedModels
using OrdinaryDiffEq
using Plots; default(fmt=:png)
using Random
Random.seed!(42)
```

    TaskLocalRNG()

## Logistic Growth with Unknown Growth Rate

We fit a logistic growth model where the per-capita growth rate $r(N)$
is unknown:

$$\frac{dN}{dt} = r(N) \cdot N$$

The true growth rate is $r(N) = r_0(1 - N/K)$ with $r_0 = 0.5$ and
$K = 10$.

``` julia
r_true(N) = 0.5 * (1.0 - N / 10.0)

function logistic!(du, u, p, t)
    du[1] = p.r(u[1]) * u[1]
end

sol_true = solve(ODEProblem(logistic!, [0.5], (0.0, 15.0), (; r=r_true)),
                 Tsit5(); saveat=0.5)
t_data = collect(sol_true.t)
data_clean = [sol_true.u[i][1] for i in 1:length(t_data)]
data_noisy = max.(data_clean .+ 0.15 * randn(length(t_data)), 0.01)
data_matrix = reshape(data_noisy, :, 1);
```

### Observed Data

<div id="fig-data">

![](26_spde_files/figure-commonmark/fig-data-output-1.svg)

Figure 1: Simulated logistic growth data

</div>

## Fitting with SPDE vs B-Spline

We compare the SPDE approximator (Matérn 3/2 penalty) against the
standard B-spline approximator (integrated squared second derivative
penalty), and a shape-constrained SPDE with a `:decreasing` constraint —
since we know the per-capita growth rate must decrease with population
size.

``` julia
uf_spde = SPDEApproximator(:r, (0.5, 10.5), 10; nu=1.5, initial=x -> 0.3)
uf_bspline = BSplineApproximator(:r, (0.5, 10.5), 10; initial=x -> 0.3)
uf_scspde = ShapeConstrainedSPDEApproximator(:r, (0.5, 10.5), 10, :decreasing;
    nu=1.5, initial=x -> 0.3)

prob_spde = PSMProblem(logistic!, [0.5], (0.0, 15.0), [uf_spde];
    data_times=t_data, data_values=data_matrix,
    obs_to_state=[1], known_params=NamedTuple(),
    likelihood=GaussianLikelihood())

prob_bspline = PSMProblem(logistic!, [0.5], (0.0, 15.0), [uf_bspline];
    data_times=t_data, data_values=data_matrix,
    obs_to_state=[1], known_params=NamedTuple(),
    likelihood=GaussianLikelihood())

prob_scspde = PSMProblem(logistic!, [0.5], (0.0, 15.0), [uf_scspde];
    data_times=t_data, data_values=data_matrix,
    obs_to_state=[1], known_params=NamedTuple(),
    likelihood=GaussianLikelihood())

sol_spde = solve(prob_spde, LAML(maxiters=100, verbose=false));
sol_bspline = solve(prob_bspline, LAML(maxiters=100, verbose=false));
sol_scspde = solve(prob_scspde, LAML(maxiters=100, verbose=false));
```

    ┌ Warning: LAML: the objective converged but the parameters did not — one more PCLS step from the reported fit moves β by 0.00405 (relative), above 0.001. The fit stopped on a flat ridge of the penalized objective: the fitted FUNCTIONS are usable, but individual coefficients and their covariance are not pinned. See `convergence.ridge` and `convergence.final_parameter_step`.
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/solver.jl:2615

### Recovered Growth Rate

<div id="fig-growth-rate">

![](26_spde_files/figure-commonmark/fig-growth-rate-output-1.svg)

Figure 2: Recovered r(N): SPDE vs B-spline vs constrained SPDE

</div>

### Fitted Trajectories

<div id="fig-trajectories">

![](26_spde_files/figure-commonmark/fig-trajectories-output-1.svg)

Figure 3: Fitted trajectories: SPDE vs B-spline vs constrained SPDE

</div>

## Effect of Smoothness Parameter $\nu$

The Matérn smoothness $\nu$ controls the differentiability of the fitted
function. Lower values give rougher fits; higher values give smoother
fits.

``` julia
sols = Dict{Float64, Any}()
for ν in [0.5, 1.5, 2.5]
    uf = SPDEApproximator(:r, (0.5, 10.5), 10; nu=ν, initial=x -> 0.3)
    prob = PSMProblem(logistic!, [0.5], (0.0, 15.0), [uf];
        data_times=t_data, data_values=data_matrix,
        obs_to_state=[1], known_params=NamedTuple(),
        likelihood=GaussianLikelihood())
    sols[ν] = solve(prob, LAML(maxiters=100, verbose=false))
end
```

<div id="fig-smoothness">

![](26_spde_files/figure-commonmark/fig-smoothness-output-1.svg)

Figure 4: Effect of Matérn smoothness ν on recovered growth rate

</div>

## Effect of Range Parameter $\rho$

The range parameter $\rho$ controls the correlation length. Smaller
ranges allow more local variation; larger ranges enforce longer-range
smoothness.

``` julia
domain_width = 10.0
sols_range = Dict{Float64, Any}()
for ρ in [1.0, 3.0, 8.0]
    uf = SPDEApproximator(:r, (0.5, 10.5), 10; nu=1.5, range_param=ρ, initial=x -> 0.3)
    prob = PSMProblem(logistic!, [0.5], (0.0, 15.0), [uf];
        data_times=t_data, data_values=data_matrix,
        obs_to_state=[1], known_params=NamedTuple(),
        likelihood=GaussianLikelihood())
    sols_range[ρ] = solve(prob, LAML(maxiters=100, verbose=false))
end
```

<div id="fig-range">

![](26_spde_files/figure-commonmark/fig-range-output-1.svg)

Figure 5: Effect of range parameter ρ on recovered growth rate

</div>

## Lotka-Volterra with SPDE

The SPDE approximator also works in multi-variable systems. Here we fit
a Rosenzweig-MacArthur predator-prey model with an unknown Holling Type
II functional response. The parameters are chosen to produce sustained
limit-cycle oscillations (H\*/K ≈ 0.25, past the Hopf bifurcation), so
that prey density H spans a range from ~0.5 to ~2.6 — providing good
coverage for identifying g(H).

``` julia
g_true(H) = H / (1.0 + 0.5 * H)

function lv!(du, u, p, t)
    H, P = u
    du[1] = 0.8 * H * (1.0 - H / 5.0) - p.g(H) * P
    du[2] = 0.9 * p.g(H) * P - 0.7 * P
end

sol_lv = solve(ODEProblem(lv!, [2.5, 1.0], (0.0, 60.0), (; g=g_true)),
               Tsit5(); saveat=0.5)
t_lv = collect(sol_lv.t)
data_H = [sol_lv.u[i][1] + 0.05 * randn() for i in 1:length(t_lv)]
data_P = [sol_lv.u[i][2] + 0.05 * randn() for i in 1:length(t_lv)]
data_lv = hcat(max.(data_H, 0.01), max.(data_P, 0.01));
```

``` julia
uf_lv_spde = SPDEApproximator(:g, (0.3, 3.0), 10; nu=1.5, initial=x -> 0.3)
uf_lv_bspline = BSplineApproximator(:g, (0.3, 3.0), 10; initial=x -> 0.3)
uf_lv_scspde = ShapeConstrainedSPDEApproximator(:g, (0.3, 3.0), 10, :inc_concave;
    nu=1.5, initial=x -> 0.2)

prob_lv_spde = PSMProblem(lv!, [2.5, 1.0], (0.0, 60.0), [uf_lv_spde];
    data_times=t_lv, data_values=Float64.(data_lv),
    obs_to_state=[1, 2], known_params=NamedTuple(),
    likelihood=GaussianLikelihood())

prob_lv_bspline = PSMProblem(lv!, [2.5, 1.0], (0.0, 60.0), [uf_lv_bspline];
    data_times=t_lv, data_values=Float64.(data_lv),
    obs_to_state=[1, 2], known_params=NamedTuple(),
    likelihood=GaussianLikelihood())

prob_lv_scspde = PSMProblem(lv!, [2.5, 1.0], (0.0, 60.0), [uf_lv_scspde];
    data_times=t_lv, data_values=Float64.(data_lv),
    obs_to_state=[1, 2], known_params=NamedTuple(),
    likelihood=GaussianLikelihood())

sol_lv_spde = solve(prob_lv_spde, LAML(maxiters=100, verbose=false));
sol_lv_bspline = solve(prob_lv_bspline, LAML(maxiters=100, verbose=false, initial_lambda=0.1));
sol_lv_scspde = solve(prob_lv_scspde, LAML(maxiters=100, verbose=false));
```

    ┌ Warning: LAML: the objective converged but the parameters did not — one more PCLS step from the reported fit moves β by 360.0 (relative), above 0.001. The fit stopped on a flat ridge of the penalized objective: the fitted FUNCTIONS are usable, but individual coefficients and their covariance are not pinned. See `convergence.ridge` and `convergence.final_parameter_step`.
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/solver.jl:2615

### Functional Response Recovery

<div id="fig-lv-functional-response">

![](26_spde_files/figure-commonmark/fig-lv-functional-response-output-1.svg)

Figure 6: Recovered functional response g(H): SPDE vs B-spline vs
constrained SPDE

</div>

### Fitted Trajectories

<div id="fig-lv-trajectories">

![](26_spde_files/figure-commonmark/fig-lv-trajectories-output-1.svg)

Figure 7: Fitted Lotka-Volterra trajectories

</div>

## Comparison Table

| Approximator            | Data Loss | Objective |
|:------------------------|----------:|----------:|
| SPDE (ν=1.5)            |    0.5116 |    0.3504 |
| SPDE+decreasing         |    0.5389 |    0.3822 |
| B-spline                |    0.6663 |    0.3331 |
| SPDE (ν=0.5)            |    0.5058 |    0.3505 |
| SPDE (ν=1.5)            |    0.5116 |    0.3504 |
| SPDE (ν=2.5)            |    0.5161 |    0.3508 |
| SPDE+inc_concave (LV)   |   95.0912 |   47.7464 |
| SPDE unconstrained (LV) |    0.5480 |    0.2847 |
| B-spline (LV)           |   94.9761 |   47.4881 |

## Profile Range Optimization

The SPDE range parameter $\rho$ controls the Matérn correlation length
and is fixed by default at $1/3$ of the domain width. We can optimize it
via profile GCV — running LAML for a grid of $\rho$ values and selecting
the one with the lowest Generalized Cross-Validation score.

``` julia
result = optimize_spde_range(prob_spde, LAML(maxiters=100, verbose=false);
    n_grid=8, verbose=true)
```

      range= 0.333 (×0.10): GCV=0.0335, loss=0.4941, edf=9.6
      range= 0.644 (×0.19): GCV=0.0334, loss=0.4944, edf=9.6
      range= 1.243 (×0.37): GCV=0.0330, loss=0.4955, edf=9.4
      range= 2.399 (×0.72): GCV=0.0318, loss=0.5015, edf=8.9
      range= 4.632 (×1.39): GCV=0.0301, loss=0.5304, edf=7.6
      range= 8.942 (×2.68): GCV=0.0281, loss=0.5673, edf=6.0
      range=17.265 (×5.18): GCV=0.0266, loss=0.5836, edf=4.9
      range=33.333 (×10.00): GCV=0.0262, loss=0.5901, edf=4.6
    Best range=33.333, GCV=0.0262

    (solution = PSMSolution((r = [0.4310566889416827, 0.4171499808735775, 0.38498877104141227, 0.33519767501150055, 0.2696621595542067, 0.2019612487679077, 0.1362919244408819, 0.0836855795061024, 0.030017095155707454, 0.004414981717215496]), 0.34609480621377964, 0.5900949887176896, 4.5724173682530935, [32.60468968806655], [0.5; 0.6200967827153916; … ; 9.976464965877284; 10.041206678410337;;], [0.4454963777822334; 0.6707835637706561; … ; 10.011521386502274; 10.092491865779007;;], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0], Dict{Symbol, Any}(:r => DataInterpolations.CubicSpline{Vector{Float64}, Vector{Float64}, Vector{Float64}, DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}, Vector{Float64}, Vector{Float64}, Float64, FindFirstFunctions.SearchProperties{Float64}}([0.4310566889416827, 0.4171499808735775, 0.38498877104141227, 0.33519767501150055, 0.2696621595542067, 0.2019612487679077, 0.1362919244408819, 0.0836855795061024, 0.030017095155707454, 0.004414981717215496], [0.5, 1.6111111111111112, 2.7222222222222223, 3.8333333333333335, 4.944444444444445, 6.055555555555555, 7.166666666666667, 8.277777777777779, 9.38888888888889, 10.5], Float64[], DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}(Float64[], Float64[]), [0.0, 1.1111111111111112, 1.1111111111111112, 1.1111111111111112, 1.1111111111111112, 1.1111111111111107, 1.1111111111111116, 1.1111111111111116, 1.1111111111111107, 1.1111111111111107], [0.0, -0.019051497119919963, -0.012510890093652091, -0.016586189426519488, 0.0023377693826528477, -0.0032887094030570334, 0.020690578421643305, -0.01598752443719916, 0.03809752176726195, 0.0], DataInterpolations.ExtrapolationType.Linear, DataInterpolations.ExtrapolationType.Linear, FindFirstFunctions.Guesser{Vector{Float64}}([0.5, 1.6111111111111112, 2.7222222222222223, 3.8333333333333335, 4.944444444444445, 6.055555555555555, 7.166666666666667, 8.277777777777779, 9.38888888888889, 10.5], Base.RefValue{Int64}(1), true), FindFirstFunctions.SearchProperties{Float64}(true, false, false, false, false, 0.0, 0.0), FindFirstFunctions.KIND_LINEAR_SCAN, false)), (V_beta = [0.009493343106023384 -0.0002157604044144287 … -1.0419965872947793e-5 -5.117992936494678e-6; -0.0002157604044144287 0.0031533319619890207 … 9.484914423258523e-7 -5.491728676201944e-6; … ; -1.0419965872947793e-5 9.484914423258523e-7 … 0.0004350653029921765 -0.0007545860392776967; -5.117992936494678e-6 -5.491728676201944e-6 … -0.0007545860392776967 0.007720483252618581], sigma2 = 0.022328753898543136, converged = true, iterations = 10, reason = :converged_tol, laml_failures = 0, criterion = :working, laml = 45.36902225158231, stationarity = 6.713621057841124e-6, smoothing_advanced = true, smoothing_fixed = false, solver = :LAML, smoothing_state = (beta = [0.4310566889416827, 0.4171499808735775, 0.38498877104141227, 0.33519767501150055, 0.2696621595542067, 0.2019612487679077, 0.1362919244408819, 0.0836855795061024, 0.030017095155707454, 0.004414981717215496], lambda = [32.60468968806655], penalties = [[2.2065047999999994 -2.935439999999999 … 0.0 0.0; -2.935439999999999 5.142009599999999 … 0.0 0.0; … ; 0.0 0.0 … 5.142009600000006 -2.9354400000000034; 0.0 0.0 … -2.9354400000000034 2.2065048000000025]], offsets = [0], sizes = [10], ranks = [10], information = [180.38991538294488 278.81668742908084 … 98.96476140981376 5.845900331773494; 278.81668742908084 439.07211763064095 … 158.46598166530714 9.345830410595369; … ; 98.96476140981376 158.46598166530714 … 3051.941010326141 394.78002341098875; 5.845900331773494 9.345830410595369 … 394.78002341098875 86.10890572633544], rss = 0.5900949887176896, residual_dof = 31, covariance_ridge = [2.523333196821742e-10, 6.067267450117002e-10, 2.2418787129075494e-10, 2.239344505075647e-10, 2.2051754340171824e-10, 2.5488981744288416e-10, 3.4766248636393653e-10, 6.490886550897224e-10, 3.2195956377072005e-9, 1.5805231002556488e-10], coefficient_score = [-2.7980123912030308e-5, -4.157232211685069e-5, 7.592849976811866e-7, -6.495636330988708e-5, -2.9823191056599363e-5, -0.0001552885005494109, -0.00011063388155529985, 3.721851806637311e-5, -0.0003226984701169, 0.0002788736879710818], names = (:r,), data_weights = [1.0; 1.0; … ; 1.0; 1.0;;], jac = :auto), ridge = false, final_parameter_step = 2.7215529895366237e-6, deferral_cap_hits = 0)), range_param = 33.33333333333334, gcv_scores = [0.03351515322751184, 0.03340892714661822, 0.03301906121833905, 0.03184663435204754, 0.030116614091089136, 0.0280799660135501, 0.026614899545789935, 0.02619200478909191], range_values = [0.3333333333333334, 0.6435659096277502, 1.2425312401049804, 2.398952243337174, 4.63165164791046, 8.942319317599088, 17.264915597437376, 33.33333333333334])

<div id="fig-profile-range">

![](26_spde_files/figure-commonmark/fig-profile-range-output-1.svg)

Figure 8: Profile GCV over SPDE range parameter

</div>

The optimized range parameter is $\rho = 33\.33$ with data loss 0.5901
(vs 0.5116 for the default range).

## Diagnostic Plots

A standard 4-panel diagnostic display assesses residual behaviour. The
QQ plot checks normality of standardized residuals, “Residuals vs
Fitted” detects systematic patterns, the histogram visualises the
residual distribution, and “Observed vs Fitted” checks overall
calibration.

``` julia
diag = psm_appraise(sol_spde)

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

![](26_spde_files/figure-commonmark/cell-19-output-1.svg)

    Durbin-Watson: 1.978

## When to Use SPDEApproximator

**Advantages over B-splines:**

- **Interpretable range parameter**: $\rho$ has a direct physical
  meaning as the correlation length
- **Smoothness control**: $\nu$ controls differentiability separately
  from the smoothing parameter
- **Principled prior**: Equivalent to a Matérn GP prior, connecting to
  spatial statistics theory
- **Sparse FEM penalty**: Tridiagonal matrices in 1D — efficient for
  large basis dimensions

**Shape-constrained variant (`ShapeConstrainedSPDEApproximator`):**

When the unknown function has known qualitative properties (e.g., a
Holling Type II response is increasing), use
`ShapeConstrainedSPDEApproximator` with the appropriate constraint
(`:increasing`, `:decreasing`, etc.). Simpler constraints like
`:increasing` or `:decreasing` tend to converge more reliably than
combined constraints like `:inc_concave`, which can trap the optimizer.
Constraints are enforced at mesh nodes, and they hold **at the nodes
only**: the cubic-spline interpolant between nodes has cardinal
functions that take negative values, so the fitted function can violate
the constraint between nodes — and the violation is material rather than
slight (a `:positive` fixture whose 10 node values are all positive,
alternating ≈5 / ≈0.007, dips to −0.121). Adding mesh nodes does **not**
cure this; more nodes help only indirectly, by letting the fitted node
values vary more smoothly relative to the spacing. Audit a fitted result
with `check_constraints`, and use `ShapeConstrainedBSplineApproximator`
when the constraint must hold everywhere — its B-spline convex-hull
property makes all 14 constraints exact.

**When to prefer B-splines:**

- Simpler setup (no range or smoothness parameters to choose)
- Well-established theory for penalized regression splines (Wood 2017)
- Slightly lower computational overhead for small problems

**Parameter guidelines:**

- `nu=1.5` (Matérn 3/2) is a good default — once differentiable,
  matching most ecological responses
- Set `range_param` to roughly the scale over which you expect the
  unknown function to vary, or use `optimize_spde_range` to select it
  automatically via profile GCV
- The overall smoothing strength (τ²) is still estimated automatically
  via LAML/GCV

## References

- Lindgren, F., Rue, H. & Lindström, J. (2011). An explicit link between
  Gaussian fields and Gaussian Markov random fields: the stochastic
  partial differential equation approach. *JRSS-B*, 73(4), 423–498.
- Miller, D.L., Glennie, R. & Seaton, A.E. (2020). Understanding the
  stochastic partial differential equation approach to smoothing.
  *JABES*.
- Wood, S.N. (2017). *Generalized Additive Models: An Introduction with
  R*. 2nd ed. CRC Press.
