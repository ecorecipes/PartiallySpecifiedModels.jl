# Bootstrap Confidence Intervals
Simon Frost
2026-12-13

- [Overview](#overview)
- [Setup](#setup)
- [The Model: SIR with Unknown Force of
  Infection](#the-model-sir-with-unknown-force-of-infection)
  - [Generate synthetic data](#generate-synthetic-data)
- [Section 1: Fit the PSM](#section-1-fit-the-psm)
  - [Fitted trajectory](#fitted-trajectory)
  - [Recovered unknown function](#recovered-unknown-function)
- [Section 2: Parametric Bootstrap](#section-2-parametric-bootstrap)
  - [Trajectory confidence intervals](#trajectory-confidence-intervals)
  - [Unknown function confidence
    intervals](#unknown-function-confidence-intervals)
- [Section 3: Nonparametric
  Bootstrap](#section-3-nonparametric-bootstrap)
  - [Trajectory confidence
    intervals](#trajectory-confidence-intervals-1)
  - [Unknown function confidence
    intervals](#unknown-function-confidence-intervals-1)
- [Section 4: Case Bootstrap](#section-4-case-bootstrap)
- [Section 5: Comparison of Bootstrap
  Methods](#section-5-comparison-of-bootstrap-methods)
  - [Side-by-side trajectory CIs](#side-by-side-trajectory-cis)
  - [Side-by-side unknown function
    CIs](#side-by-side-unknown-function-cis)
  - [Quantitative comparison](#quantitative-comparison)
- [Section 6: Bootstrap with Non-Gaussian
  Likelihoods](#section-6-bootstrap-with-non-gaussian-likelihoods)
  - [Generate Poisson data](#generate-poisson-data)
  - [Fit with Poisson likelihood](#fit-with-poisson-likelihood)
  - [Parametric bootstrap with Poisson
    likelihood](#parametric-bootstrap-with-poisson-likelihood)
- [Section 7: Diagnostic Plots](#section-7-diagnostic-plots)
- [Practical Guidance](#practical-guidance)
  - [Choosing a bootstrap method](#choosing-a-bootstrap-method)
  - [Tips](#tips)

## Overview

When fitting a partially specified model, point estimates of the unknown
function and fitted trajectories are rarely sufficient — we also need
**uncertainty quantification**. Bootstrap confidence intervals provide a
distribution-free (or distribution-aware) approach to estimating the
variability of both the fitted trajectories and the recovered unknown
functions.

`PartiallySpecifiedModels.jl` implements two bootstrap methods:

| Method | Description | Assumptions |
|----|----|----|
| `:parametric` | Simulate new data from the fitted likelihood (e.g., $N(\hat\mu, \hat\sigma)$ or $\text{Pois}(\hat\mu)$) | Correct likelihood family |
| `:nonparametric` | Resample residuals with replacement per state (Gaussian likelihood only) | Exchangeable residuals |

This vignette demonstrates both methods on an SIR epidemic model with a
nonparametric force of infection, compares the resulting confidence
intervals, and shows how the parametric bootstrap adapts to non-Gaussian
likelihoods.

## Setup

``` julia
using PartiallySpecifiedModels
using PartiallySpecifiedModels: solve
using OrdinaryDiffEq
using Plots
using Statistics
using Random
Random.seed!(7)
```

    TaskLocalRNG()

## The Model: SIR with Unknown Force of Infection

We consider an SIR epidemic model where the force of infection
$\lambda(I/N)$ is unknown. The true transmission follows a **power-law**
form:

$$
\lambda(I/N) = \beta \left(\frac{I}{N}\right)^\alpha, \quad \beta = 0.5, \; \alpha = 0.9
$$

This departs slightly from the standard mass-action
$\lambda = \beta \cdot I/N$ ($\alpha = 1$), which makes the
nonparametric recovery more interesting.

``` julia
function sir_true!(du, u, p, t)
    S, I, R = u
    N = 1000.0
    prev = I / N
    λ = 0.5 * prev^0.9
    du[1] = -λ * S
    du[2] =  λ * S - 0.25 * I
    du[3] =  0.25 * I
end
```

    sir_true! (generic function with 1 method)

### Generate synthetic data

We simulate the true model and observe $I(t)$ daily with Gaussian noise
($\sigma = 5$):

![](29_bootstrap_files/figure-commonmark/cell-4-output-1.svg)

The prevalence range determines the B-spline domain:

    Prevalence range: 0.005 – 0.2264
    B-spline domain: (0.0, 0.272)

## Section 1: Fit the PSM

We model $\lambda(I/N)$ with a shape-constrained B-spline (10 knots,
increasing with $\lambda(0) = 0$). The `inc_zero_left` constraint is
biologically motivated: the force of infection must be zero when there
are no infected individuals, and should increase with prevalence.

``` julia
function sir_psm!(du, u, p, t)
    S, I, R = u
    λ = p.λ(I / p.N)
    du[1] = -λ * S
    du[2] =  λ * S - p.γ * I
    du[3] =  p.γ * I
end
```

    sir_psm! (generic function with 1 method)

``` julia
approx_λ = ShapeConstrainedBSplineApproximator(:λ, foi_domain, 10,
    :inc_zero_left; initial = 0.4)

prob = PSMProblem(
    sir_psm!, u0, tspan, [approx_λ];
    data_times = data_times,
    data_values = reshape(I_obs, :, 1),
    obs_to_state = [2],
    known_params = (γ = 0.25, N = N_pop),
    likelihood = GaussianLikelihood(),
    solver = Tsit5()
)

sol = solve(prob, LAML(maxiters=100, verbose=false))
```

    PSMSolution((λ = [-3.450872772266186, -3.559081300702191, -3.7767381599936094, -3.9139215599687405, -3.908886618080431, -3.810724499210267, -3.7526265198397204, -3.7461157294080363, -3.746115729408081]), 578.253515831142, 1100.2478720695135, 2.945771860304823, [618.3562141397583], [10.0; 16.284171783098202; … ; 5.941996680919342; 5.048527100365834;;], [3.6696475510497084; 19.43055459411787; … ; 5.397424420239482; 10.498804562183409;;], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0  …  31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0], Dict{Symbol, Any}(:λ => PartiallySpecifiedModels._SCBSplineEval{Float64}([0.0, 0.031225317449255146, 0.05929268129923923, 0.0819317301236283, 0.10169716548455066, 0.12156138521636001, 0.1434521626031915, 0.16663735382786637, 0.1899722380852838, 0.2133071223427002], 0.0, 0.272, 0.03885714285714286, 25.735294117647058, 10, 0.030698991849376633, 0.18997223808528363, 0.7629572961299166, 0.6005301095658763, 0.030698991849376633)), (V_beta = [0.0007556256541924964 -0.00025750606857937624 … 9.528706046912908e-7 9.528706046903382e-7; -0.00025750606857937624 0.00012760115307406387 … 3.177504997684923e-5 3.177504997681747e-5; … ; 9.528706046912908e-7 3.177504997684923e-5 … 0.0025467866154714773 0.0025467866154689316; 9.528706046903382e-7 3.177504997681747e-5 … 0.0025467866154689316 0.004163977446790326], sigma2 = 28.912631417212257, converged = true, iterations = 28, reason = :converged_tol, laml_failures = 0, criterion = :working, laml = -76.87965339579233, stationarity = 7.3005652542201815e-6, smoothing_advanced = true, smoothing_fixed = false, solver = :LAML, smoothing_state = (beta = [-3.450872772266186, -3.559081300702191, -3.7767381599936094, -3.9139215599687405, -3.908886618080431, -3.810724499210267, -3.7526265198397204, -3.7461157294080363, -3.746115729408081], lambda = [618.3562141397583], penalties = [[1.0 -1.0 … 0.0 0.0; -1.0 2.0 … 0.0 0.0; … ; 0.0 0.0 … 2.0 -1.0; 0.0 0.0 … -1.0 1.0]], offsets = [0], sizes = [9], ranks = [8], information = [31861.12257646414 94014.3615248041 … 21.883818585615973 0.0; 94014.3615248041 282719.22382327745 … 207.7734664850029 0.0; … ; 21.883818585615973 207.7734664850029 … 7.4512290516343915 0.0; 0.0 0.0 … 0.0 0.0], rss = 1100.2478720695135, residual_dof = 40, covariance_ridge = [3.2479479790603897e-8, 2.8395593725155697e-7, 6.669741733005127e-8, 2.3194510478200235e-8, 1.3406625943805335e-8, 8.603572935764997e-9, 2.8146069140494033e-9, 1.2441646573311508e-9, 6.183572141397583e-10], coefficient_score = [-0.0011555479946707692, -0.012059819480754186, -0.01581671612347435, -0.01454583505726248, -0.006720739526606678, -0.0008257757845520075, 0.0032378142985578506, 0.0004297744990804375, -2.760436548622967e-11], names = (:λ,), data_weights = [1.0; 1.0; … ; 1.0; 1.0;;], jac = :auto), ridge = false, final_parameter_step = 1.1950263896950997e-6, deferral_cap_hits = 2))

    Data loss (SS): 1100.2
    EDF:            2.95
    Smoothing λ:    [618.4]

### Fitted trajectory

``` julia
plot(data_times, I_true, label="True I(t)", lw=2, color=:black, ls=:dash,
     xlabel="Time (days)", ylabel="Infected",
     title="PSM fit: SIR with unknown λ(I/N)")
scatter!(data_times, I_obs, label="Observed", ms=4, alpha=0.5, color=:steelblue)
plot!(data_times, sol.fitted_values[:, 1], label="PSM fit", lw=2, color=:red)
```

![](29_bootstrap_files/figure-commonmark/cell-9-output-1.svg)

### Recovered unknown function

``` julia
prev_grid = range(0.005, 0.14, length=100)
λ_true = [0.5 * p^0.9 for p in prev_grid]
λ_est = [sol.unknown_functions[:λ](p) for p in prev_grid]

plot(prev_grid, λ_true, label="True λ(I/N)", lw=2, color=:black, ls=:dash,
     xlabel="Prevalence (I/N)", ylabel="Force of infection λ",
     title="Recovered unknown function")
plot!(prev_grid, λ_est, label="Estimated λ(I/N)", lw=2, color=:red)
```

![](29_bootstrap_files/figure-commonmark/cell-10-output-1.svg)

## Section 2: Parametric Bootstrap

The **parametric bootstrap** generates pseudo-data by sampling from the
fitted likelihood:

$$
I^*_t \sim N\bigl(\hat{I}(t),\; \hat\sigma^2\bigr)
$$

Each replicate is refit with LAML, producing a distribution of fitted
trajectories and unknown function curves. Pointwise quantiles give the
confidence intervals.

``` julia
bs_param = bootstrap(sol, prob, LAML(maxiters=80, verbose=false);
    nboot=50, method=:parametric, rng=Random.Xoshiro(42), verbose=true)
```

    Bootstrap replicate 1 / 50
    Bootstrap replicate 2 / 50
    Bootstrap replicate 3 / 50
    Bootstrap replicate 50 / 50
    Bootstrap complete: 50 / 50 successful

    BootstrapResult([-3.535466914235224 -3.568632501866948 … -3.8691767627948987 -3.8691767627949383; -3.484346072891859 -3.552237275209812 … -3.856736146403554 -3.8567361464035868; … ; -3.4913628621256017 -3.5582028080039807 … -3.876701196304597 -3.8767011963046265; -3.5137613562457117 -3.539371944577016 … -3.7740866989952577 -3.7740866989952964], [10.0; 15.872547767383562; … ; 5.762161126508523; 4.875321843619675;;; 10.0; 16.190978576216917; … ; 5.881340710214526; 4.990457133057567;;; 10.0; 15.911392467502331; … ; 5.726177767889462; 4.848003759101205;;; … ;;; 10.0; 16.071346343146423; … ; 6.167815655285179; 5.234665639421776;;; 10.0; 16.117817913252317; … ; 5.934302085852129; 5.035709097668881;;; 10.0; 16.16082151754724; … ; 5.7491458861512825; 4.871339882349635], Dict(:λ => [0.0 3.469446951953614e-18 … -3.469446951953614e-18 -3.469446951953614e-18; 0.0019961583320492853 0.0020620514601277402 … 0.002048938347631094 0.002047269777437851; … ; 0.1525570474906103 0.15337238176332701 … 0.15259035397347148 0.1568107604083062; 0.15401789355153875 0.15485133368741566 … 0.15404037369698434 0.1584156971019241]), Dict(:λ => [0.0, 0.0027474747474747476, 0.005494949494949495, 0.008242424242424242, 0.01098989898989899, 0.013737373737373737, 0.016484848484848484, 0.019232323232323233, 0.02197979797979798, 0.024727272727272726  …  0.24727272727272728, 0.25002020202020203, 0.25276767676767675, 0.25551515151515153, 0.25826262626262625, 0.261010101010101, 0.26375757575757575, 0.2665050505050505, 0.26925252525252524, 0.272]), (lower = [10.0; 15.711786280797135; … ; 5.4585873354104635; 4.614848095162788;;], upper = [10.0; 16.785606447727893; … ; 6.318782261727731; 5.407868891991413;;]), Dict(:λ => (lower = [-6.938893903907228e-18, 0.0019658446724639157, 0.003925305892672815, 0.005878625382718783, 0.007829391398572558, 0.00977446591762332, 0.01171306677530499, 0.013642765086045339, 0.015558413197138786, 0.01746390323466083  …  0.13659063385377185, 0.1378897105971175, 0.13918865644469924, 0.1404874877584876, 0.14178622090045295, 0.14308487223256589, 0.1443834581167969, 0.14568199491511644, 0.146980498989495, 0.14827898670190304], upper = [3.469446951953614e-18, 0.002191286149582159, 0.004357243883578908, 0.006496622179501801, 0.008608170014862401, 0.010690636367172275, 0.01274277021394296, 0.014763320532686041, 0.01675103630091307, 0.018704666496135607  …  0.14978875002046652, 0.1515876727598829, 0.15338722622987389, 0.15521552465371313, 0.1570722067767223, 0.1589295712656512, 0.1607874816473159, 0.16264580144853247, 0.1645043941961169, 0.16636312341688528])), 0.95, 50, Dict{Symbol, Matrix{Float64}}(), Dict(:λ => [50, 50, 50, 50, 50, 50, 50, 50, 50, 50  …  50, 50, 50, 50, 50, 50, 50, 50, 50, 50]), 0, 0)

### Trajectory confidence intervals

``` julia
plot(data_times, I_true, label="True I(t)", lw=2, color=:black, ls=:dash,
     xlabel="Time (days)", ylabel="Infected",
     title="Parametric bootstrap: trajectory CI")
scatter!(data_times, I_obs, label="Observed", ms=3, alpha=0.4, color=:steelblue)
plot!(data_times, sol.fitted_values[:, 1], label="PSM fit", lw=2, color=:red)
plot!(data_times, bs_param.ci_fitted.lower[:, 1],
      fillrange=bs_param.ci_fitted.upper[:, 1],
      fillalpha=0.2, color=:red, label="95% CI", ls=:dot, lw=0)
```

![](29_bootstrap_files/figure-commonmark/cell-12-output-1.svg)

### Unknown function confidence intervals

``` julia
uf_grid = bs_param.uf_grid[:λ]
plot(prev_grid, λ_true, label="True λ(I/N)", lw=2, color=:black, ls=:dash,
     xlabel="Prevalence (I/N)", ylabel="Force of infection λ",
     title="Parametric bootstrap: unknown function CI")
plot!(uf_grid, bs_param.ci_uf[:λ].lower,
      fillrange=bs_param.ci_uf[:λ].upper,
      fillalpha=0.2, color=:red, label="95% CI", ls=:dot, lw=0)
plot!(prev_grid, λ_est, label="Estimated λ(I/N)", lw=2, color=:red)
```

![](29_bootstrap_files/figure-commonmark/cell-13-output-1.svg)

    Parametric bootstrap: 50 / 50 replicates succeeded
      stalled smoothing selection: 0, flat-ridge exits: 0

The two extra counts come from the per-replicate convergence
diagnostics. `n_smoothing_stalled` is the number of successful
replicates whose smoothing parameter never left its initial value (the
fit converged before Fellner–Schall could act on it); `n_ridge` is the
number whose objective converged while the coefficients could still move
along a flat ridge (`convergence.ridge`). Both are usable draws at the
level of the fitted *function* — which is all the bands here use — and
the package summarises them in one aggregate warning instead of a
warning per replicate.

## Section 3: Nonparametric Bootstrap

The **nonparametric bootstrap** resamples the residuals
$\hat{e}_t = I_t - \hat{I}(t)$ with replacement and adds them to the
fitted values to create pseudo-data:

$$
I^*_t = \hat{I}(t) + \hat{e}_{\pi(t)}
$$

where $\pi$ is a random permutation with replacement. This makes no
assumption about the error distribution — only that residuals are
exchangeable.

``` julia
bs_nonparam = bootstrap(sol, prob, LAML(maxiters=80, verbose=false);
    nboot=50, method=:nonparametric, rng=Random.Xoshiro(42), verbose=true)
```

    Bootstrap replicate 1 / 50
    Bootstrap replicate 2 / 50
    Bootstrap replicate 3 / 50
    Bootstrap replicate 50 / 50
    Bootstrap complete: 50 / 50 successful

    BootstrapResult([-3.498086034431378 -3.5314639190406276 … -3.6727370653500486 -3.672737065350081; -3.4393731314651377 -3.5486204791592 … -3.8705465160179653 -3.8705465160179897; … ; -3.5101770881781094 -3.551007159235012 … -3.6957245216706966 -3.695724521670722; -3.532542162299619 -3.582040070797635 … -4.009774375706267 -4.009774375706286], [10.0; 16.276883444142342; … ; 6.112053855712965; 5.1960428361684405;;; 10.0; 16.407381214721255; … ; 5.681069394715854; 4.8206807388216975;;; 10.0; 15.962863255175135; … ; 6.172447660915865; 5.2396897285759;;; … ;;; 10.0; 15.710824464922053; … ; 5.629929219710152; 4.753401106052399;;; 10.0; 16.091548241801835; … ; 5.641866145839135; 4.7761539086099845;;; 10.0; 15.795668603127053; … ; 5.56051515355452; 4.69583675881621], Dict(:λ => [0.0 0.0 … -3.469446951953614e-18 0.0; 0.002070703697902538 0.0021108387647434113 … 0.002038361900713905 0.001985126262697725; … ; 0.1600909636719649 0.15450964642509363 … 0.16066056376701032 0.1488798433203934; 0.16186495218221517 0.15596853197950006 … 0.16239472353652087 0.15015080438718817]), Dict(:λ => [0.0, 0.0027474747474747476, 0.005494949494949495, 0.008242424242424242, 0.01098989898989899, 0.013737373737373737, 0.016484848484848484, 0.019232323232323233, 0.02197979797979798, 0.024727272727272726  …  0.24727272727272728, 0.25002020202020203, 0.25276767676767675, 0.25551515151515153, 0.25826262626262625, 0.261010101010101, 0.26375757575757575, 0.2665050505050505, 0.26925252525252524, 0.272]), (lower = [10.0; 15.797766284924382; … ; 5.5761333184395365; 4.708788736944353;;], upper = [10.0; 16.727540760704404; … ; 6.273115561127211; 5.347404851210422;;]), Dict(:λ => (lower = [-6.938893903907228e-18, 0.001984496186499181, 0.003962741052191395, 0.005932972251193025, 0.007894853793111684, 0.009847844035311791, 0.01179134096050591, 0.01372474255140664, 0.015647446790726553, 0.01755885166117821  …  0.1382477459987903, 0.13961991501965948, 0.14098008970638903, 0.14232449768141472, 0.14366881881134605, 0.14501306757036542, 0.14634346806411858, 0.14763572715892823, 0.14892794426847214, 0.15022014038538323], upper = [3.469446951953614e-18, 0.0021839865046204814, 0.0043409549506607205, 0.006470000609216875, 0.008570218751385123, 0.010640704648261634, 0.012680553570942561, 0.01468886079052409, 0.016669069566225703, 0.018621595803225595  …  0.15124332776959815, 0.15334900225631257, 0.1554556394425727, 0.1575631189909354, 0.15967132056395733, 0.16178012382419538, 0.1638894084342063, 0.16599905405654686, 0.16810894035377386, 0.1702189469884441])), 0.95, 50, Dict{Symbol, Matrix{Float64}}(), Dict(:λ => [50, 50, 50, 50, 50, 50, 50, 50, 50, 50  …  50, 50, 50, 50, 50, 50, 50, 50, 50, 50]), 0, 0)

### Trajectory confidence intervals

``` julia
plot(data_times, I_true, label="True I(t)", lw=2, color=:black, ls=:dash,
     xlabel="Time (days)", ylabel="Infected",
     title="Nonparametric bootstrap: trajectory CI")
scatter!(data_times, I_obs, label="Observed", ms=3, alpha=0.4, color=:steelblue)
plot!(data_times, sol.fitted_values[:, 1], label="PSM fit", lw=2, color=:red)
plot!(data_times, bs_nonparam.ci_fitted.lower[:, 1],
      fillrange=bs_nonparam.ci_fitted.upper[:, 1],
      fillalpha=0.2, color=:blue, label="95% CI", ls=:dot, lw=0)
```

![](29_bootstrap_files/figure-commonmark/cell-16-output-1.svg)

### Unknown function confidence intervals

``` julia
plot(prev_grid, λ_true, label="True λ(I/N)", lw=2, color=:black, ls=:dash,
     xlabel="Prevalence (I/N)", ylabel="Force of infection λ",
     title="Nonparametric bootstrap: unknown function CI")
plot!(bs_nonparam.uf_grid[:λ], bs_nonparam.ci_uf[:λ].lower,
      fillrange=bs_nonparam.ci_uf[:λ].upper,
      fillalpha=0.2, color=:blue, label="95% CI", ls=:dot, lw=0)
plot!(prev_grid, λ_est, label="Estimated λ(I/N)", lw=2, color=:red)
```

![](29_bootstrap_files/figure-commonmark/cell-17-output-1.svg)

    Nonparametric bootstrap: 50 / 50 replicates succeeded

## Section 4: Case Bootstrap

> [!WARNING]
>
> ### Case bootstrap has been removed
>
> The **case bootstrap** resamples entire observation rows with
> replacement. For time series data from ODE models, this scrambles the
> temporal structure — a resampled dataset might place the peak
> observation at an early time point. This produces unreliable CIs and
> high failure rates. Case resampling is designed for cross-sectional
> (i.i.d.) data, not time-ordered dynamical systems. For this reason
> `method=:case` has been removed from the package (requesting it raises
> an error).
>
> For ODE-based PSMs, use **parametric** or **nonparametric** bootstrap
> instead.

## Section 5: Comparison of Bootstrap Methods

### Side-by-side trajectory CIs

``` julia
p_traj = plot(data_times, I_true, label="True", lw=2, color=:black, ls=:dash,
     xlabel="Time (days)", ylabel="Infected",
     title="Trajectory CI comparison", legend=:topright)
scatter!(p_traj, data_times, I_obs, label="Data", ms=2, alpha=0.3, color=:gray)

plot!(p_traj, data_times, bs_param.ci_fitted.lower[:, 1],
      fillrange=bs_param.ci_fitted.upper[:, 1],
      fillalpha=0.2, color=:red, label="Parametric", ls=:dot, lw=0)
plot!(p_traj, data_times, bs_nonparam.ci_fitted.lower[:, 1],
      fillrange=bs_nonparam.ci_fitted.upper[:, 1],
      fillalpha=0.2, color=:blue, label="Nonparametric", ls=:dot, lw=0)
plot!(p_traj, data_times, sol.fitted_values[:, 1], label="Fit", lw=2, color=:red)
```

![](29_bootstrap_files/figure-commonmark/cell-19-output-1.svg)

### Side-by-side unknown function CIs

``` julia
p_uf = plot(prev_grid, λ_true, label="True λ", lw=2, color=:black, ls=:dash,
     xlabel="Prevalence (I/N)", ylabel="λ(I/N)",
     title="Unknown function CI comparison", legend=:topleft)

plot!(p_uf, bs_param.uf_grid[:λ], bs_param.ci_uf[:λ].lower,
      fillrange=bs_param.ci_uf[:λ].upper,
      fillalpha=0.2, color=:red, label="Parametric", ls=:dot, lw=0)
plot!(p_uf, bs_nonparam.uf_grid[:λ], bs_nonparam.ci_uf[:λ].lower,
      fillrange=bs_nonparam.ci_uf[:λ].upper,
      fillalpha=0.2, color=:blue, label="Nonparametric", ls=:dot, lw=0)
plot!(p_uf, prev_grid, λ_est, label="Fit", lw=2, color=:red)
```

![](29_bootstrap_files/figure-commonmark/cell-20-output-1.svg)

### Quantitative comparison

    Method          | n_success | CI width at peak | Mean UF CI width | UF coverage
    -------------------------------------------------------------------------------------
    Parametric      | 50/50     | 9.6              | 0.00564          | 87.0%
    Nonparametric   | 50/50     | 6.8              | 0.0055           | 82.0%

**Interpretation:**

- On this dataset (`n = 41`, `nboot = 50`), the **parametric** bootstrap
  produces somewhat wider intervals and higher unknown-function coverage
  than the **nonparametric** residual bootstrap. Two effects contribute:
  the parametric sampler draws fresh Gaussian noise with
  degrees-of-freedom–adjusted variance
  $\hat\sigma^2 = \text{RSS}/(n - \text{EDF})$ (including normal tails),
  whereas raw residual resampling draws from the finite set of $n$
  in-sample residuals (whose variance is shrunk by $(n - \text{EDF})/n$
  because the fitted curve absorbs part of the noise).
- Both methods achieve 100% replicate convergence and closely track the
  true epidemic trajectory; their differences shrink as $n$ and `nboot`
  grow.

> [!IMPORTANT]
>
> ### Bootstrap coverage and smoothing bias
>
> The bootstrap CIs may show **less than nominal coverage** (e.g., 70%
> instead of 95%) for the unknown function $\lambda(I/N)$. This is a
> well-known limitation: the smoothing penalty introduces **bias** in
> the estimated function (pulling it towards linearity), and the
> bootstrap only captures **sampling variability** around the biased
> estimate — not the bias itself.
>
> This is analogous to the bias–variance tradeoff in kernel smoothing
> and GAMs (Nychka 1988, Wood 2006 §6.10). Two approaches give better
> coverage:
>
> 1.  **Bayesian credible intervals** from the LAML posterior covariance
>     (see [Vignette 14: MCMC](../14_mcmc/14_mcmc.qmd)) — these account
>     for smoothing uncertainty by design.
> 2.  **Undersmoothing** — using more knots or smaller λ reduces bias at
>     the cost of wider CIs.
>
> For **trajectory** CIs (fitted values at observed times), bootstrap
> coverage is typically much closer to nominal because the ODE
> integration integrates out local bias in the unknown function.

## Section 6: Bootstrap with Non-Gaussian Likelihoods

A key advantage of the parametric bootstrap is that it **respects the
likelihood family**. When fitting count data with `PoissonLikelihood()`,
the parametric bootstrap samples $I^*_t \sim \text{Pois}(\hat{I}(t))$
instead of adding Gaussian noise. This naturally produces integer
pseudo-data with variance proportional to the mean.

### Generate Poisson data

![](29_bootstrap_files/figure-commonmark/cell-22-output-1.svg)

### Fit with Poisson likelihood

``` julia
prob_pois = PSMProblem(
    sir_psm!, u0, tspan,
    [ShapeConstrainedBSplineApproximator(:λ, foi_domain, 10, :inc_zero_left; initial = 0.4)];
    data_times = data_times,
    data_values = reshape(I_pois, :, 1),
    obs_to_state = [2],
    known_params = (γ = 0.25, N = N_pop),
    likelihood = PoissonLikelihood(),
    solver = Tsit5()
)

sol_pois = solve(prob_pois, LAML(maxiters=100, verbose=false))
```

    PSMSolution((λ = [-3.539670284323781, -3.579041794376387, -3.690958005763948, -3.794870204951429, -3.876295459816653, -3.915872458588337, -3.923319685081398, -3.9235275552940716, -3.9235275552940982]), 131.40500687094888, 2425.5318776718914, 2.3360337009017296, [40.33308208571861], [10.0; 15.788726113284667; … ; 5.413256836292446; 4.566332193626374;;], [6.0; 19.0; … ; 8.0; 7.0;;], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0  …  31.0, 32.0, 33.0, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 40.0], Dict{Symbol, Any}(:λ => PartiallySpecifiedModels._SCBSplineEval{Float64}([0.0, 0.028609706175029385, 0.0561299481845879, 0.08077191576185308, 0.10300866071399441, 0.12352423857558657, 0.14325152865137575, 0.16283387459403614, 0.18241218995801786, 0.20199050532199908], 0.0, 0.272, 0.03885714285714286, 25.735294117647058, 10, 0.028428128814117576, 0.18241218995801778, 0.7222603626693296, 0.5038537042201113, 0.028428128814117576)), (V_beta = [0.013463177581263532 -0.0035348885009596253 … 0.002145068813986151 0.0021450688139840056; -0.0035348885009596253 0.002138383265037244 … 0.0008468373537649147 0.0008468373537640678; … ; 0.002145068813986151 0.0008468373537649147 … 0.053896468933711035 0.05389646893365713; 0.0021450688139840056 0.0008468373537640678 … 0.05389646893365713 0.07869001180924393], sigma2 = 1.0, converged = true, iterations = 15, reason = :converged_tol, laml_failures = 0, criterion = :working, laml = -136.01085785647646, stationarity = 2.935490184263756e-8, smoothing_advanced = true, smoothing_fixed = false, solver = :LAML, smoothing_state = nothing, ridge = false, final_parameter_step = 3.152809521781928e-9, deferral_cap_hits = 1))

    Poisson fit — data_loss: 2425.5, EDF: 2.34

### Parametric bootstrap with Poisson likelihood

The parametric bootstrap now samples from $\text{Pois}(\hat\mu_t)$:

``` julia
bs_pois = bootstrap(sol_pois, prob_pois, LAML(maxiters=80, verbose=false);
    nboot=50, method=:parametric, rng=Random.Xoshiro(42), verbose=true)
```

    Bootstrap replicate 1 / 50
    Bootstrap replicate 2 / 50
    Bootstrap replicate 3 / 50
    Bootstrap replicate 50 / 50
    Bootstrap complete: 50 / 50 successful

    BootstrapResult([-3.5305471616126383 -3.5724929909426977 … -3.9563584226396253 -3.9563584226396595; -3.5376918618768243 -3.583249104507404 … -3.871446995313585 -3.871446995313621; … ; -3.5629511565658714 -3.5961906489017714 … -3.8297386630445356 -3.8297386624523795; -3.5150601133924604 -3.5687830759777657 … -4.046902098691169 -4.0469020986912065], [10.0; 15.866736863132292; … ; 5.568580700452765; 4.70488286665569;;; 10.0; 15.76545798314281; … ; 5.313292825676917; 4.478968320873597;;; 10.0; 15.404850595201953; … ; 5.374870068647474; 4.513033673556681;;; … ;;; 10.0; 15.407558623501062; … ; 4.99350509613185; 4.189862952250207;;; 10.0; 15.58212852652951; … ; 5.038526116264762; 4.233870256254931;;; 10.0; 15.955208426513892; … ; 6.108838902921195; 5.182627702936768], Dict(:λ => [0.0 -6.938893903907228e-18 … -6.938893903907228e-18 -6.938893903907228e-18; 0.0019967749366421837 0.001979077956871852 … 0.0019427631813285669 0.002015221108397608; … ; 0.1507653075143332 0.1555878630586125 … 0.15898585911340463 0.14445682037340318; 0.1521053459618551 0.15704543978181565 … 0.1605048495863078 0.14568185593246247]), Dict(:λ => [0.0, 0.0027474747474747476, 0.005494949494949495, 0.008242424242424242, 0.01098989898989899, 0.013737373737373737, 0.016484848484848484, 0.019232323232323233, 0.02197979797979798, 0.024727272727272726  …  0.24727272727272728, 0.25002020202020203, 0.25276767676767675, 0.25551515151515153, 0.25826262626262625, 0.261010101010101, 0.26375757575757575, 0.2665050505050505, 0.26925252525252524, 0.272]), (lower = [10.0; 15.24084946091422; … ; 4.71338803391195; 3.939390112055171;;], upper = [10.0; 16.084000982095137; … ; 6.101506067728147; 5.177778378924855;;]), Dict(:λ => (lower = [-6.938893903907228e-18, 0.0018635533578635632, 0.0037324276765328883, 0.005606729572748565, 0.007481521491816747, 0.009354159917538673, 0.01122728238039677, 0.01309566883011301, 0.014957421586731927, 0.016815672336127643  …  0.13276502431110607, 0.13381131978894303, 0.13489163821930428, 0.13608878605649247, 0.13728588691530466, 0.1384829486254703, 0.13967997901671864, 0.14087698591877904, 0.14207397716138076, 0.14327096057425318], upper = [0.0, 0.0020452194144106165, 0.004078260294858346, 0.0060982652980258, 0.008104377080595629, 0.010095738299250447, 0.012071491610672874, 0.014030779671545575, 0.015972745138551164, 0.017897012251893506  …  0.14896959636932122, 0.15058792536560714, 0.1522064806409784, 0.15382523390521108, 0.15544415686808127, 0.1570632212393651, 0.1586823987288386, 0.1603016610462779, 0.1619209799014591, 0.1635403270041582])), 0.95, 50, Dict{Symbol, Matrix{Float64}}(), Dict(:λ => [50, 50, 50, 50, 50, 50, 50, 50, 50, 50  …  50, 50, 50, 50, 50, 50, 50, 50, 50, 50]), 0, 0)

``` julia
p1 = plot(data_times, I_true, label="True I(t)", lw=2, color=:black, ls=:dash,
     xlabel="Time (days)", ylabel="Infected (count)",
     title="Poisson bootstrap: trajectory CI")
scatter!(p1, data_times, I_pois, label="Data", ms=3, alpha=0.4, color=:purple)
plot!(p1, data_times, sol_pois.fitted_values[:, 1], label="PSM fit", lw=2, color=:purple)
plot!(p1, data_times, bs_pois.ci_fitted.lower[:, 1],
      fillrange=bs_pois.ci_fitted.upper[:, 1],
      fillalpha=0.2, color=:purple, label="95% CI", ls=:dot, lw=0)

p2 = plot(prev_grid, λ_true, label="True λ", lw=2, color=:black, ls=:dash,
     xlabel="Prevalence (I/N)", ylabel="λ(I/N)",
     title="Poisson bootstrap: unknown function CI")
plot!(p2, bs_pois.uf_grid[:λ], bs_pois.ci_uf[:λ].lower,
      fillrange=bs_pois.ci_uf[:λ].upper,
      fillalpha=0.2, color=:purple, label="95% CI", ls=:dot, lw=0)
λ_pois_est = [sol_pois.unknown_functions[:λ](p) for p in prev_grid]
plot!(p2, prev_grid, λ_pois_est, label="Estimated λ", lw=2, color=:purple)

plot(p1, p2, layout=(1, 2), size=(900, 400))
```

![](29_bootstrap_files/figure-commonmark/cell-26-output-1.svg)

Note how the Poisson CIs are **narrower near zero** (where counts are
small and Poisson variance is low) and **wider at the peak** (where
counts — and hence Poisson variance — are large). This
heteroscedasticity is automatically captured by the parametric
bootstrap.

## Section 7: Diagnostic Plots

Standard 4-panel diagnostics for the primary Gaussian fit help verify
that the residuals are well-behaved:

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

![](29_bootstrap_files/figure-commonmark/cell-27-output-1.svg)

    Durbin-Watson: 1.971

A Durbin-Watson statistic near 2 indicates no strong autocorrelation in
the residuals, supporting the validity of the bootstrap CIs (which
assume approximately independent errors).

> [!TIP]
>
> ### See Also
>
> - [Vignette 14: MCMC](../14_mcmc/14_mcmc.qmd) — Bayesian credible
>   intervals via NUTS sampling
> - [Vignette 24: Variational](../24_variational/24_variational.qmd) —
>   approximate Bayesian posterior intervals
> - [Vignette 27: Predator–Prey Functional
>   Response](../27_predator_prey/27_predator_prey.qmd) — bootstrap CIs
>   on a shape-constrained functional response
> - [Vignette 28: Fisheries](../28_fisheries/28_fisheries.qmd) — Poisson
>   parametric bootstrap on count data

## Practical Guidance

### Choosing a bootstrap method

| Scenario | Recommended method |
|----|----|
| Gaussian noise, well-specified model | `:parametric` — accounts for EDF-adjusted variance and Gaussian tails |
| Count data (Poisson, NegBin) | `:parametric` — respects variance–mean relationship |
| Suspect non-Gaussian errors | `:nonparametric` — no distributional assumption |
| Quick exploratory analysis | `:parametric` with `nboot=50` |

> [!NOTE]
>
> The `:case` bootstrap (resampling entire rows) has been **removed**
> because it scrambles the temporal structure of ODE/DDE data; the
> `:nonparametric` method requires a Gaussian likelihood.

### Tips

- **Start with `nboot=50–100`** to check the method works, then increase
  to 200+ for publication-quality CIs.
- **Check `bs.n_success`**: if many replicates fail (\< 80% success),
  the model may be unstable. Try increasing `maxiters` or simplifying
  the approximator (fewer knots).
- **Then check `bs.n_smoothing_stalled` and `bs.n_ridge`**: replicates
  that converged without ever moving the smoothing parameter, or that
  stopped on a flat ridge. A few of either is normal on resampled data;
  if most replicates stall, raise `maxiters` or lower `warmup`, and if
  most exit on a ridge, trust the function-level bands but not
  coefficient-level summaries.
- **Set `rng=Random.Xoshiro(seed)`** for reproducibility.
- The parametric bootstrap is the default for good reason: it is fast,
  well-calibrated, and adapts to the likelihood family. Use the
  nonparametric bootstrap when you have reason to doubt the error model
  (Gaussian likelihood only).
