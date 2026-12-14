# Variational Inference for PSMs
Simon Frost
2026-12-13

- [Overview](#overview)
- [Logistic Growth with Unknown
  Rate](#logistic-growth-with-unknown-rate)
- [Variational vs LAML Comparison](#variational-vs-laml-comparison)
  - [Posterior Mean vs LAML Estimate](#posterior-mean-vs-laml-estimate)
  - [Posterior Uncertainty Bands](#posterior-uncertainty-bands)
  - [Posterior Standard Deviations](#posterior-standard-deviations)
  - [ELBO Convergence](#elbo-convergence)
  - [Summary](#summary)
- [Diagnostic Plots](#diagnostic-plots)
- [When to Use Variational
  Inference](#when-to-use-variational-inference)

## Overview

The `VariationalSolver` provides **fast approximate Bayesian inference**
using mean-field variational inference (VI). Instead of sampling the
full posterior via MCMC (which can be slow), VI approximates the
posterior $p(\theta|Y)$ with a factored Gaussian:

$$q(\theta) = \prod_i \mathcal{N}(\mu_i, \sigma_i^2)$$

and optimizes the **Evidence Lower Bound (ELBO)**:

$$\text{ELBO}(\phi) = \mathbb{E}_{q_\phi}[\log p(Y|\theta)] - \text{KL}(q_\phi \| p(\theta))$$

using Adam with the reparameterization trick
$\theta_s = \mu + \sigma \odot \epsilon_s$ where
$\epsilon_s \sim \mathcal{N}(0, I)$.

``` julia
using PartiallySpecifiedModels
using OrdinaryDiffEq
using Plots
using Statistics
using Random
Random.seed!(101)
```

    TaskLocalRNG()

## Logistic Growth with Unknown Rate

``` julia
r_true(N) = 0.5 * (1.0 - N / 10.0)

function logistic!(du, u, p, t)
    N = u[1]
    du[1] = p.r(N) * N
end

sol_true = solve(ODEProblem(logistic!, [1.0], (0.0, 15.0), (; r=r_true)),
                 Tsit5(); saveat=1.0)
t_data = collect(sol_true.t)
data_N = [sol_true.u[i][1] + 0.2 * randn() for i in 1:length(t_data)]
data_matrix = reshape(max.(data_N, 0.01), :, 1)
```

    16×1 Matrix{Float64}:
     1.274007414296277
     1.4645379737327895
     2.409309950739993
     3.5333428841228947
     4.828137394120333
     5.964074176452511
     6.770285162981015
     8.320197574402293
     8.556931479890913
     9.179132164054051
     9.69242946906661
     9.368315794503628
     9.646430195211575
     9.838729183117538
     9.734267115654383
     9.675865210104417

## Variational vs LAML Comparison

``` julia
uf = BSplineApproximator(:r, (0.5, 10.5), 8)

prob = PSMProblem(logistic!, [1.0], (0.0, 15.0), [uf];
    data_times=t_data, data_values=Float64.(data_matrix),
    obs_to_state=[1], known_params=NamedTuple())

sol_vi = solve(prob, VariationalSolver(maxiters=3000, n_elbo_samples=20,
                                        lr=0.005, prior_scale=2.0, verbose=false))
sol_laml = solve(prob, LAML(maxiters=100, verbose=false))
```

    PSMSolution((r = [0.49788737506875996, 0.4216460352665418, 0.3454046954352204, 0.26916335566526955, 0.1929220160355443, 0.11668067579489509, 0.040439333462139716, -0.03580201029572526]), 0.2460622845392446, 0.49212453567227815, 1.9999762338569138, [1.6705248127021138e6], [1.0; 1.5789374780727898; … ; 9.77337707276336; 9.796070596840991;;], [1.274007414296277; 1.4645379737327895; … ; 9.734267115654383; 9.675865210104417;;], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0], Dict{Symbol, Any}(:r => DataInterpolations.CubicSpline{Vector{Float64}, Vector{Float64}, Vector{Float64}, DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}, Vector{Float64}, Vector{Float64}, Float64, FindFirstFunctions.SearchProperties{Float64}}([0.49788737506875996, 0.4216460352665418, 0.3454046954352204, 0.26916335566526955, 0.1929220160355443, 0.11668067579489509, 0.040439333462139716, -0.03580201029572526], [0.5, 1.9285714285714286, 3.357142857142857, 4.785714285714286, 6.214285714285714, 7.642857142857143, 9.071428571428571, 10.5], Float64[], DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}(Float64[], Float64[]), [0.0, 1.4285714285714286, 1.4285714285714286, 1.4285714285714284, 1.4285714285714288, 1.4285714285714288, 1.428571428571428, 1.4285714285714288], [0.0, -2.57074053864624e-11, 1.726597648777636e-11, 1.37072959696779e-10, -1.5329452510226043e-10, -1.3200112537912366e-9, -7.174527185849727e-10, 0.0], DataInterpolations.ExtrapolationType.Linear, DataInterpolations.ExtrapolationType.Linear, FindFirstFunctions.Guesser{Vector{Float64}}([0.5, 1.9285714285714286, 3.357142857142857, 4.785714285714286, 6.214285714285714, 7.642857142857143, 9.071428571428571, 10.5], Base.RefValue{Int64}(1), true), FindFirstFunctions.SearchProperties{Float64}(true, false, false, false, false, 0.0, 0.0), FindFirstFunctions.KIND_LINEAR_SCAN, false)), (V_beta = [0.0019482697900462958 0.0015614589453390492 … -0.00037256546220556266 -0.0007593659311521353; 0.0015614589453390492 0.0012603505693797555 … -0.0002451810048838553 -0.0005462849039865814; … ; -0.00037256546220556266 -0.0002451810048838553 … 0.00039174129649206135 0.0005191254602438564; -0.0007593659311521353 -0.0005462849039865814 … 0.0005191254602438564 0.0007322101845716577], sigma2 = 0.03515169287515111, converged = true, iterations = 9, reason = :converged_tol, laml_failures = 0, criterion = :working, laml = 17.410142094550864, stationarity = 1.5327770149416628e-7, smoothing_advanced = true, smoothing_fixed = false, solver = :LAML, smoothing_state = (beta = [0.49788737506875996, 0.4216460352665418, 0.3454046954352204, 0.26916335566526955, 0.1929220160355443, 0.11668067579489509, 0.040439333462139716, -0.03580201029572526], lambda = [1.6705248127021138e6], penalties = [[551.4393679148059 -1250.6362074888355 … 4.241841291652356 -0.7069735486087253; -1250.6362074888355 3387.8172449330127 … -25.451047749914135 4.241841291652352; … ; 4.2418412916523565 -25.45104774991414 … 3387.817244933013 -1250.636207488835; -0.7069735486087253 4.241841291652352 … -1250.636207488835 551.4393679148054]], offsets = [0], sizes = [8], ranks = [6], information = [4.34916006497211 25.741663621056247 … 9.440243746429458 0.4954876755216864; 25.741663621056247 158.6114707195132 … 58.74775634552097 2.6345642784903336; … ; 9.440243746429458 58.74775634552097 … 1413.396768158987 313.73867227854896; 0.4954876755216864 2.6345642784903336 … 313.73867227854896 105.58965628752789], rss = 0.49212453567227815, residual_dof = 14, covariance_ridge = [0.000921193151152613, 0.005659432927173183, 0.00804036281871285, 0.008210429247489638, 0.008210429268102601, 0.00804036296008561, 0.005659434181958481, 0.0009211932523931085], coefficient_score = [2.730141986188178e-5, 0.0001426827720774626, -0.00022642468825154194, -0.0052353462014879115, 0.009324968418569002, 0.011781722867211464, -0.01651299710427237, 0.0015807156961068491], names = (:r,), data_weights = [1.0; 1.0; … ; 1.0; 1.0;;], jac = :auto), ridge = false, final_parameter_step = 7.387604596071045e-6, deferral_cap_hits = 0))

### Posterior Mean vs LAML Estimate

``` julia
r_vi = sol_vi.unknown_functions[:r]
r_laml = sol_laml.unknown_functions[:r]
N_grid = range(0.5, 10.5, length=100)

p1 = plot(N_grid, r_true.(N_grid), label="True r(N)", lw=2, color=:black,
          xlabel="Population N", ylabel="r(N)", title="Per-Capita Growth Rate")
plot!(p1, N_grid, [r_vi(n) for n in N_grid], label="VI posterior mean", lw=2)
plot!(p1, N_grid, [r_laml(n) for n in N_grid], label="LAML", lw=2, ls=:dash)
p1
```

![](24_variational_files/figure-commonmark/cell-5-output-1.svg)

### Posterior Uncertainty Bands

The variational solver provides posterior standard deviations for each
spline coefficient. We can draw posterior samples to visualize pointwise
uncertainty:

``` julia
post_mu = sol_vi.convergence[:posterior_mean]
post_std = sol_vi.convergence[:posterior_std]

n_samples = 200
N_plot = collect(range(0.5, 10.5, length=100))
r_samples = zeros(n_samples, length(N_plot))
mesh = collect(range(0.5, 10.5, length=length(post_mu)))
for s in 1:n_samples
    beta_s = post_mu .+ post_std .* randn(length(post_mu))
    itp = PartiallySpecifiedModels.build_bspline_evaluator(mesh, beta_s)
    for (j, n) in enumerate(N_plot)
        r_samples[s, j] = itp(n)
    end
end

r_lo = [quantile(r_samples[:, j], 0.025) for j in 1:length(N_plot)]
r_hi = [quantile(r_samples[:, j], 0.975) for j in 1:length(N_plot)]
r_mean = [mean(r_samples[:, j]) for j in 1:length(N_plot)]

p2 = plot(N_plot, r_true.(N_plot), label="True r(N)", lw=2, color=:black,
          xlabel="Population N", ylabel="r(N)", title="VI Posterior Uncertainty (95% CI)")
plot!(p2, N_plot, r_mean, ribbon=(r_mean .- r_lo, r_hi .- r_mean),
      fillalpha=0.3, label="VI ± 95% CI", lw=2)
p2
```

![](24_variational_files/figure-commonmark/cell-6-output-1.svg)

Note how the uncertainty bands are narrowest in the middle and
upper-middle population range ($N \approx 2\text{--}9$) where
observations span the dynamic trajectory, and widen at both boundaries:
at the lower boundary ($N < 1$, below the initial condition $N(0) = 1$)
where no data fall, and near/above carrying capacity ($N \approx 10$)
where $dN/dt = r(N)\cdot N \approx 0$ weakens identifiability.

### Posterior Standard Deviations

``` julia
println("Posterior standard deviations per spline coefficient:")
for i in 1:length(post_std)
    println("  β[$i]: μ=$(round(post_mu[i], digits=3)) ± $(round(post_std[i], digits=3))")
end
i_max = argmax(post_std)
i_min = argmin(post_std)
println("\nLargest posterior uncertainty is at boundary knot β[$i_max] (sd = $(round(post_std[i_max], digits=3)), " *
        "followed by upper boundary β[$(length(post_std))] with sd = $(round(post_std[end], digits=3))), " *
        "while interior knot β[$i_min] is most tightly constrained (sd = $(round(post_std[i_min], digits=3))).")
```

    Posterior standard deviations per spline coefficient:
      β[1]: μ=0.512 ± 0.053
      β[2]: μ=0.429 ± 0.016
      β[3]: μ=0.343 ± 0.016
      β[4]: μ=0.256 ± 0.016
      β[5]: μ=0.185 ± 0.014
      β[6]: μ=0.128 ± 0.014
      β[7]: μ=0.047 ± 0.008
      β[8]: μ=-0.067 ± 0.024

    Largest posterior uncertainty is at boundary knot β[1] (sd = 0.053, followed by upper boundary β[8] with sd = 0.024), while interior knot β[7] is most tightly constrained (sd = 0.008).

### ELBO Convergence

``` julia
if haskey(sol_vi.convergence, :elbo_history)
    elbo_hist = sol_vi.convergence[:elbo_history]
    p3 = plot(elbo_hist, label="ELBO", xlabel="Iteration", ylabel="ELBO",
              title="ELBO Convergence", lw=1)
    p3
end
```

![](24_variational_files/figure-commonmark/cell-8-output-1.svg)

### Summary

``` julia
println("VI:   loss=$(round(sol_vi.data_loss, digits=3)), edf=$(round(sol_vi.edf, digits=1)), " *
        "r(5)=$(round(r_vi(5.0), digits=3))")
println("LAML: loss=$(round(sol_laml.data_loss, digits=3)), edf=$(round(sol_laml.edf, digits=1)), " *
        "r(5)=$(round(r_laml(5.0), digits=3))")
println("True: r(5)=$(round(r_true(5.0), digits=3))")
```

    VI:   loss=0.443, edf=4.1, r(5)=0.244
    LAML: loss=0.492, edf=2.0, r(5)=0.258
    True: r(5)=0.25

## Diagnostic Plots

A standard 4-panel diagnostic display assesses residual behaviour. The
QQ plot checks normality of standardized residuals, “Residuals vs
Fitted” detects systematic patterns, the histogram visualises the
residual distribution, and “Observed vs Fitted” checks overall
calibration.

``` julia
diag = psm_appraise(sol_vi)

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

![](24_variational_files/figure-commonmark/cell-10-output-1.svg)

    Durbin-Watson: 2.817

## When to Use Variational Inference

- **Speed**: 10-100× faster than MCMC for uncertainty quantification
- **Scalability**: Works well with many parameters (unlike MCMC which
  mixes slowly)
- **Uncertainty**: Provides approximate posterior std for each parameter
  — correctly wider in data-sparse regions
- **Tradeoff**: Mean-field assumption underestimates posterior
  correlations; posterior mean can oscillate where the function is
  weakly identified (near carrying capacity in this example)
- Best when you need **quick uncertainty estimates** rather than exact
  posterior samples
