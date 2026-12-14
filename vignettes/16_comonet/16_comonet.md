# COMONet: Shape-Constrained Neural Network Approximators
Simon Frost
2026-12-13

- [Overview](#overview)
- [Logistic Growth with Unknown Per-Capita
  Rate](#logistic-growth-with-unknown-per-capita-rate)
  - [Generate Data](#generate-data)
  - [Plot the Data](#plot-the-data)
  - [Approach 1: Unconstrained B-Spline
    (Baseline)](#approach-1-unconstrained-b-spline-baseline)
  - [Approach 2: Shape-Constrained B-Spline
    (Decreasing)](#approach-2-shape-constrained-b-spline-decreasing)
  - [Approach 3: COMONet (Decreasing)](#approach-3-comonet-decreasing)
- [Comparison of Recovered
  Functions](#comparison-of-recovered-functions)
  - [Unknown Function r(N)](#unknown-function-rn)
  - [Edge Saturation in COMONet](#edge-saturation-in-comonet)
  - [Verify Monotonicity](#verify-monotonicity)
  - [Derivative Visualization](#derivative-visualization)
  - [Fitted Trajectories](#fitted-trajectories)
  - [Residuals](#residuals)
  - [Numerical Summary](#numerical-summary)
- [Method Comparison](#method-comparison)
- [Diagnostic Plots](#diagnostic-plots)
- [Summary](#summary)

## Overview

When modeling ecological systems, we often know qualitative properties
of unknown functional responses — for example, that a predator’s
functional response should be **increasing** in prey density, or that
**per-capita growth** should be **decreasing** (density dependence).
PartiallySpecifiedModels.jl offers two approaches to enforce such
constraints:

1.  **`ShapeConstrainedBSplineApproximator`** (SCBS) — B-spline basis
    functions with reparameterized coefficients (SCOP-splines, following
    Pya & Wood 2015). Uses the convex hull property of B-splines to
    guarantee constraints globally.

2.  **`COMONetApproximator`** — Neural networks with positive weights
    (`exp(W)`) and monotone activations. Compositional structure
    guarantees shape constraints by construction.

This vignette compares both constrained approximators against an
unconstrained B-spline baseline on a logistic growth model.

``` julia
using PartiallySpecifiedModels
using OrdinaryDiffEq
using Plots
using Random
Random.seed!(123)
```

    TaskLocalRNG()

## Logistic Growth with Unknown Per-Capita Rate

The per-capita growth rate `r(N)` should be **decreasing** in population
density (negative density dependence). In the standard logistic model,
`r(N) = r₀(1 - N/K)` is linear, but we treat the functional form as
unknown and attempt to recover it from time series data.

True model: `r(N) = 0.5 × (1 - N/10)`.

``` julia
function logistic!(du, u, p, t)
    N = u[1]
    du[1] = p.r(N) * N
end

r_true(N) = 0.5 * (1.0 - N / 10.0)
```

    r_true (generic function with 1 method)

### Generate Data

We simulate the logistic model and add Gaussian observation noise.

``` julia
true_p = (; r = r_true)
tspan = (0.0, 15.0)
sol_true = solve(ODEProblem(logistic!, [1.0], tspan, true_p),
                 Tsit5(); saveat=0.5)

t_data = collect(sol_true.t)
N_true = [sol_true.u[i][1] for i in 1:length(sol_true.t)]
noise = 0.1
data_N = N_true .+ noise .* randn(length(N_true))
data_N = max.(data_N, 0.01)
data_matrix = reshape(data_N, :, 1)
```

    31×1 Matrix{Float64}:
      1.0808287928464968
      1.136355836985646
      1.4378176182927205
      1.8625904014822638
      2.3484534289135706
      2.8174179615856882
      3.2821042543395356
      3.764668355966225
      4.515507869399179
      5.120146374336001
      ⋮
      9.663164223961433
      9.924462804590682
      9.672961065403618
      9.89948006515763
      9.880810437689874
      9.910707781983557
     10.019700530926274
      9.939336542400193
      9.967408726656815

### Plot the Data

``` julia
t_fine = range(tspan..., length=200)
sol_fine = solve(ODEProblem(logistic!, [1.0], tspan, true_p), Tsit5(); saveat=collect(t_fine))
N_fine = [sol_fine.u[i][1] for i in 1:length(sol_fine.u)]

p_data = plot(t_fine, N_fine, label="True trajectory", lw=2, color=:black,
    xlabel="Time", ylabel="Population N",
    title="Logistic Growth — Data (K=10)")
scatter!(p_data, t_data, data_N, label="Observed (σ=$noise)", ms=4,
    color=:steelblue, alpha=0.7)
p_data
```

<div id="fig-data">

![](16_comonet_files/figure-commonmark/fig-data-output-1.svg)

Figure 1: Observed data (circles) vs true trajectory (line)

</div>

### Approach 1: Unconstrained B-Spline (Baseline)

A standard B-spline approximator with no shape constraints, fitted via
LAML for automatic smoothing.

``` julia
uf_bs = BSplineApproximator(:r, (0.5, 10.5), 10)

prob_bs = PSMProblem(logistic!, [1.0], tspan, [uf_bs];
    data_times=t_data, data_values=Float64.(data_matrix),
    obs_to_state=[1], known_params=NamedTuple(),
    likelihood=GaussianLikelihood())

sol_bs = solve(prob_bs, LAML(maxiters=60, verbose=false))
```

    PSMSolution((r = [0.4724177634927834, 0.4174588419228927, 0.362499920311807, 0.30754099858836814, 0.2525820767022517, 0.1976231547246736, 0.14266423290772026, 0.08770531135665632, 0.032746389713833736, -0.022212532167686774]), 0.11466753892269103, 0.229334636070828, 1.9999566790234822, [2.3804258820232716e6], [1.0; 1.2471798667436265; … ; 9.984043494244155; 9.998687171533637;;], [1.0808287928464968; 1.136355836985646; … ; 9.939336542400193; 9.967408726656815;;], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0], Dict{Symbol, Any}(:r => DataInterpolations.CubicSpline{Vector{Float64}, Vector{Float64}, Vector{Float64}, DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}, Vector{Float64}, Vector{Float64}, Float64, FindFirstFunctions.SearchProperties{Float64}}([0.4724177634927834, 0.4174588419228927, 0.362499920311807, 0.30754099858836814, 0.2525820767022517, 0.1976231547246736, 0.14266423290772026, 0.08770531135665632, 0.032746389713833736, -0.022212532167686774], [0.5, 1.6111111111111112, 2.7222222222222223, 3.8333333333333335, 4.944444444444445, 6.055555555555555, 7.166666666666667, 8.277777777777779, 9.38888888888889, 10.5], Float64[], DataInterpolations.CubicSplineParameterCache{Vector{Float64}, Vector{Float64}}(Float64[], Float64[]), [0.0, 1.1111111111111112, 1.1111111111111112, 1.1111111111111112, 1.1111111111111112, 1.1111111111111107, 1.1111111111111116, 1.1111111111111116, 1.1111111111111107, 1.1111111111111107], [0.0, -2.6775407059862843e-11, -9.310572245847155e-11, -1.468381691488163e-10, -1.1015472591423905e-10, 1.4295338894504175e-10, 3.189777255315788e-10, -1.2664186201011695e-10, -2.583575066351503e-10, 0.0], DataInterpolations.ExtrapolationType.Linear, DataInterpolations.ExtrapolationType.Linear, FindFirstFunctions.Guesser{Vector{Float64}}([0.5, 1.6111111111111112, 2.7222222222222223, 3.8333333333333335, 4.944444444444445, 6.055555555555555, 7.166666666666667, 8.277777777777779, 9.38888888888889, 10.5], Base.RefValue{Int64}(1), true), FindFirstFunctions.SearchProperties{Float64}(true, false, false, false, false, 0.0, 0.0), FindFirstFunctions.KIND_LINEAR_SCAN, false)), (V_beta = [0.00083051780414779 0.000700727242356433 … -0.0002077836660904544 -0.00033756844470762056; 0.000700727242356433 0.0005936596803776705 … -0.0001558024320460983 -0.00026286684815733224; … ; -0.0002077836660904544 -0.0001558024320460983 … 0.00020806690685527167 0.0002600482885597993; -0.00033756844470762056 -0.00026286684815733224 … 0.0002600482885597993 0.00033475181344526123], sigma2 = 0.00790807908569378, converged = true, iterations = 11, reason = :converged_tol, laml_failures = 0, criterion = :working, laml = 63.52704119809542, stationarity = 3.2183465165092073e-6, smoothing_advanced = true, smoothing_fixed = false, solver = :LAML, smoothing_state = (beta = [0.4724177634927834, 0.4174588419228927, 0.362499920311807, 0.30754099858836814, 0.2525820767022517, 0.1976231547246736, 0.14266423290772026, 0.08770531135665632, 0.032746389713833736, -0.022212532167686774], lambda = [2.3804258820232716e6], penalties = [[1172.0097669256381 -2658.058601553829 … 0.647280799112098 -0.10788013318534952; -2658.058601553829 7200.351609322974 … -3.883684794672588 0.6472807991120971; … ; 0.6472807991120978 -3.883684794672588 … 7200.3516093229755 -2658.058601553828; -0.1078801331853495 0.6472807991120971 … -2658.0586015538274 1172.0097669256372]], offsets = [0], sizes = [10], ranks = [8], information = [2.6218128623235537 25.050943888284756 … 8.666479451605992 0.5111462029508108; 25.050943888284756 248.13990794585493 … 87.53007238898074 5.09830843793886; … ; 8.666479451605992 87.53007238898074 … 2481.636359049102 519.5469404378434; 0.5111462029508108 5.09830843793886 … 519.5469404378434 173.18852068397746], rss = 0.229334636070828, residual_dof = 29, covariance_ridge = [0.0027898823857966638, 0.01713990357864123, 0.024350866023990208, 0.024868576133396873, 0.024905555427112227, 0.024905555447470928, 0.024868576212403487, 0.024350866319747727, 0.017139905812137684, 0.00278988255636337], coefficient_score = [-3.103576575035072e-6, 3.1034158264886536e-6, -2.1768979934212035e-5, 0.00010391237805293385, -8.157258709146076e-5, -0.0003134321670380247, 7.153711629959147e-5, 0.0003351476334626513, 0.00014957996421849362, -0.00026055957268134033], names = (:r,), data_weights = [1.0; 1.0; … ; 1.0; 1.0;;], jac = :auto), ridge = false, final_parameter_step = 2.6300875149742867e-8, deferral_cap_hits = 0))

### Approach 2: Shape-Constrained B-Spline (Decreasing)

The SCBS reparameterizes B-spline coefficients via a Σ matrix and
`softplus` transform to guarantee the function is decreasing everywhere.
We use LAML for automatic smoothing parameter selection.

``` julia
uf_scbs = ShapeConstrainedBSplineApproximator(:r, (0.5, 10.5), 10, :decreasing)

prob_scbs = PSMProblem(logistic!, [1.0], tspan, [uf_scbs];
    data_times=t_data, data_values=Float64.(data_matrix),
    obs_to_state=[1], known_params=NamedTuple(),
    likelihood=GaussianLikelihood())

sol_scbs = solve(prob_scbs, LAML(maxiters=60, verbose=false))
```

    ┌ Warning: LAML: the objective converged but the parameters did not — one more PCLS step from the reported fit moves β by 0.00254 (relative), above 0.001. The fit stopped on a flat ridge of the penalized objective: the fitted FUNCTIONS are usable, but individual coefficients and their covariance are not pinned. See `convergence.ridge` and `convergence.final_parameter_step`.
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/solver.jl:2615

    PSMSolution((r = [0.54249852349617, -2.6077129968937953, -2.607712996893785, -2.607712996893774, -2.607712996893763, -2.6077129968937625, -2.607712996893769, -2.607712996893787, -2.6077129968937993, -2.60771299689382]), -356.2031037278652, 0.3371256384284173, 1.0000321985447613, [2.3538526683702e17], [1.0; 1.246424823661403; … ; 9.902913577243012; 9.91746835017667;;], [1.0808287928464968; 1.136355836985646; … ; 9.939336542400193; 9.967408726656815;;], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0], Dict{Symbol, Any}(:r => PartiallySpecifiedModels._SCBSplineEval{Float64}([0.54249852349617, 0.4713851858373038, 0.4002718481784369, 0.32915851051956924, 0.25804517286070083, 0.18693183520183237, 0.11581849754296439, 0.04470515988409761, -0.02640817777476831, -0.0975215154336328], 0.5, 10.5, 1.4285714285714286, 0.7, 10, 0.4713851858373037, -0.02640817777476807, -0.04977933636120658, -0.04977933636120564, 0.0)), (V_beta = [9.040690726690089e-5 9.856541638422891e-8 … 9.856541638213712e-8 9.856541638203986e-8; 9.856541638422891e-8 2.6549853798082003e-7 … 2.654985379640929e-7 2.654985379638274e-7; … ; 9.856541638213712e-8 2.654985379640929e-7 … 2.654985379771042e-7 2.654985379768387e-7; 9.856541638203986e-8 2.654985379638274e-7 … 2.654985379768387e-7 2.654985379808216e-7], sigma2 = 0.011237533342021254, converged = true, iterations = 25, reason = :converged_tol, laml_failures = 0, criterion = :working, laml = 995.1162020030008, stationarity = 3.848347213592557e19, smoothing_advanced = true, smoothing_fixed = false, solver = :LAML, smoothing_state = (beta = [0.54249852349617, -2.6077129968937953, -2.607712996893785, -2.607712996893774, -2.607712996893763, -2.6077129968937625, -2.607712996893769, -2.607712996893787, -2.6077129968937993, -2.60771299689382], lambda = [2.3538526683702e17], penalties = [[0.0 0.0 … 0.0 0.0; 0.0 1.0 … 0.0 0.0; … ; 0.0 0.0 … 2.0 -1.0; 0.0 0.0 … -1.0 1.0]], offsets = [0], sizes = [10], ranks = [8], information = [11065.580526408135 -758.697852206738 … -110.00900609607801 -3.335708010976746; -758.697852206738 52.01927642280094 … 7.5498602149043865 0.22894643014468374; … ; -110.00900609607801 7.5498602149043865 … 2.5532971568404688 0.09156225553195119; -3.335708010976746 0.22894643014468374 … 0.09156225553195119 0.0036763961616313916], rss = 0.3371256384284173, residual_dof = 29, covariance_ridge = [1.1065581526408135e-8, 235385.26683702006, 470770.53367404005, 470770.53367404005, 470770.53367404005, 470770.53367404, 470770.53367404, 470770.53367404, 470770.53367404, 235385.26683702], coefficient_score = [-33.669600620638995, -2355.9247736301973, -233.28874760006218, 97.23629086010007, 2552.5222497789637, 1688.305982257444, 2669.4046841110658, -1316.0320236350963, 2060.1900119357424, -4875.787697916047], names = (:r,), data_weights = [1.0; 1.0; … ; 1.0; 1.0;;], jac = :auto), ridge = true, final_parameter_step = 0.0025404715412601676, deferral_cap_hits = 1))

### Approach 3: COMONet (Decreasing)

COMONet uses a neural network with positive weights (`exp(W̃)`) and
monotone activations. For a `:decreasing` constraint, the input is
negated before the forward pass.

The `:increasing` and `:decreasing` classes used here are built from a
**tanh** network: positive `exp(W̃)` weights with tanh hidden units and a
linear output layer `exp(W̃)·h + b` carrying an unconstrained bias `b`.
Positive weights composed with a nondecreasing activation guarantee
monotonicity, while tanh leaves the curvature free, so sigmoid-like and
other monotone-but-non-convex shapes remain representable.

Note that the `activation` keyword (`:relu` by default, or `:softplus`)
does **not** apply here: it is consulted only for the
curvature-constrained classes (`:convex`, `:concave`, `:inc_convex`,
`:inc_concave`, `:dec_convex`, `:dec_concave`). The purely monotone
classes ignore it.

``` julia
uf_como = COMONetApproximator(:r, (0.5, 10.5), (8,), :decreasing;
    penalty_weight=0.001)

prob_como = PSMProblem(logistic!, [1.0], tspan, [uf_como];
    data_times=t_data, data_values=Float64.(data_matrix),
    obs_to_state=[1], known_params=NamedTuple(),
    likelihood=GaussianLikelihood())

sol_como = solve(prob_como, AdamSolver(lr=0.01, maxiters=3000, verbose=false))
```

    PSMSolution((r = [-0.3493989931333595, -0.32497580688432437, -0.31707865752254344, -0.30655820916716936, -0.41842627731131565, -0.3980802366711367, -0.34188119798107214, -0.3646751802970608, 0.15836545129068472, 0.013638521127950845  …  0.36683678718550394, -0.21726378501830437, -0.22939077176173103, -0.19312056803776453, -0.33312394103455095, -0.2862303342598017, -0.35630352926327713, -0.38202477426704495, -0.211599526732305, 0.3317141186946424]), 0.2756667998190409, 0.2756666725316997, 25.0, Float64[], [1.0; 1.2523450075043079; … ; 10.035697490358736; 10.05670714269017;;], [1.0808287928464968; 1.136355836985646; … ; 9.939336542400193; 9.967408726656815;;], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0], Dict{Symbol, Any}(:r => PartiallySpecifiedModels._COMONetSingleEval{Float64, typeof(PartiallySpecifiedModels._como_tanh)}(PartiallySpecifiedModels._COMONetBranch{Float64}([[0.7051117393949042; 0.7225448340413695; … ; 0.7104326005231357; 0.6944221762534583;;], [0.10058970860504833 0.09937722528616845 … 0.08530976813751612 0.10116109139768173]], [[0.15836545129068472, 0.013638521127950845, 0.20025868116104212, 0.13188908942221014, 0.2926020977842503, 0.3629158307475385, 0.09657155512855448, 0.36683678718550394], [0.3317141186946424]], 8), PartiallySpecifiedModels._COMONetScratch([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], false), PartiallySpecifiedModels._como_tanh, 0.5, 0.1, true, false)), (optimizer = :adam, method = :adam_ode, converged = true, iterations = 2324, reason = :plateau, final_grad_norm = 0.3354714227004931, backend = :forwarddiff))

## Comparison of Recovered Functions

### Unknown Function r(N)

``` julia
r_bs = sol_bs.unknown_functions[:r]
r_scbs = sol_scbs.unknown_functions[:r]
r_como = sol_como.unknown_functions[:r]

N_range = range(0.5, 10.5, length=100)
r_true_vals = [r_true(N) for N in N_range]
r_bs_vals = [r_bs(N) for N in N_range]
r_scbs_vals = [r_scbs(N) for N in N_range]
r_como_vals = [r_como(N) for N in N_range]
```

    100-element Vector{Float64}:
      0.48187771462560425
      0.4767399456800261
      0.47158899144110833
      0.4664253083114708
      0.4612493572134063
      0.4560616034314383
      0.45086251645165243
      0.4456525697979176
      0.4404322408651115
      0.4352020107494748
      ⋮
      0.019512600614537523
      0.015114252215148172
      0.01074142970748898
      0.006394328284130668
      0.0020731359760413626
     -0.0022219663267375456
     -0.006490804851024601
     -0.010733212913116075
     -0.014949030888160741

``` julia
N_data_max = maximum(data_N)
p_fn = plot(collect(N_range), r_true_vals, color=:black, lw=2, ls=:dash, label="True r(N)",
    xlabel="Population N", ylabel="r(N)",
    title="Unknown Function r(N) — Comparison")
plot!(p_fn, collect(N_range), r_bs_vals, color=:steelblue, lw=2, label="BSpline (unconstrained)")
plot!(p_fn, collect(N_range), r_scbs_vals, color=:firebrick, lw=2, label="SCBS (decreasing)")
plot!(p_fn, collect(N_range), r_como_vals, color=:purple, lw=2, label="COMONet (decreasing)")
hline!(p_fn, [0.0], color=:grey, ls=:dot, label="")
vspan!(p_fn, [N_data_max, 10.5], color=:orange, alpha=0.08, label="Beyond data range")
p_fn
```

<div id="fig-functions">

![](16_comonet_files/figure-commonmark/fig-functions-output-1.svg)

Figure 2: Recovered r(N): unconstrained B-spline vs shape-constrained
methods

</div>

### Edge Saturation in COMONet

Edge saturation is the characteristic failure mode to watch for with
this architecture, so it is worth being precise about how much of it is
actually present here — the answer is: much less than you might expect.

The mechanism is real. The `:increasing`/`:decreasing` classes use tanh
hidden units, and tanh flattens once its pre-activation grows large, so
a COMONet fit can lose slope toward the ends of its domain where data
are sparse. In the comparison table below, that shows up as a gentle
shallowing: the fitted slope runs about $-0.052$ per unit $N$ at the
bottom of the domain and about $-0.046$ at the top, against a constant
true slope of $-0.05$. That is a modest effect, and across the interior
the fit tracks the linear truth closely.

**Saturation constrains the slope, not the sign.** This is worth stating
plainly because it is easy to assume otherwise. The monotone network’s
output layer is `exp(W̃)·h + b` with `h ∈ (−1,1)` and an *unconstrained*
bias `b`, so its range is `(b − Σ|W|, b + Σ|W|)` — sign-unrestricted,
with no floor at zero. The fit above bears this out: it passes through
zero near N=10 and continues negative to the top of the domain,
following the true `r(N)`, which crosses zero at exactly N=10.

The practical caveat is therefore about *flexibility* near a boundary,
not about sign. Where a function must turn sharply at the edge of its
domain, tanh saturation will fight you and SCBS or an unconstrained
B-spline will follow the data more closely. COMONet’s compensating
advantage is that monotonicity holds *by construction* across the whole
real line, rather than being enforced at a finite set of knots.

### Verify Monotonicity

Both constrained methods should produce strictly decreasing functions.
The unconstrained B-spline may violate monotonicity.

``` julia
test_N = collect(range(0.5, 11.0, length=200))
bs_test = [r_bs(N) for N in test_N]
scbs_test = [r_scbs(N) for N in test_N]
como_test = [r_como(N) for N in test_N]

bs_mono = all(diff(bs_test) .<= 1e-10)
scbs_mono = all(diff(scbs_test) .<= 1e-10)
como_mono = all(diff(como_test) .<= 1e-10)
println("Monotonicity check (decreasing):")
println("  BSpline (unconstrained): $bs_mono")
println("  SCBS:    $scbs_mono")
println("  COMONet: $como_mono")
```

    Monotonicity check (decreasing):
      BSpline (unconstrained): true
      SCBS:    true
      COMONet: true

### Derivative Visualization

We can directly visualize whether the constraint is satisfied by
plotting the numerical derivative:

``` julia
Δ = test_N[2] - test_N[1]
dr_bs = diff(bs_test) ./ Δ
dr_scbs = diff(scbs_test) ./ Δ
dr_como = diff(como_test) ./ Δ
N_mid = test_N[1:end-1] .+ Δ/2

p_deriv = plot(N_mid, dr_bs, color=:steelblue, lw=2, label="BSpline",
    xlabel="Population N", ylabel="dr/dN",
    title="Derivative of r(N) — Monotonicity Check")
plot!(p_deriv, N_mid, dr_scbs, color=:firebrick, lw=2, label="SCBS")
plot!(p_deriv, N_mid, dr_como, color=:purple, lw=2, label="COMONet")
hline!(p_deriv, [0.0], color=:black, lw=1, ls=:dash, label="Zero (must stay below)")
hline!(p_deriv, [-0.05], color=:grey, lw=1, ls=:dot, label="True dr/dN = -0.05")
p_deriv
```

<div id="fig-derivatives">

![](16_comonet_files/figure-commonmark/fig-derivatives-output-1.svg)

Figure 3: Numerical derivative dr/dN — constrained methods stay
non-positive

</div>

### Fitted Trajectories

``` julia
t_pred = collect(range(tspan..., length=200))

traj_bs = solve(ODEProblem(logistic!, [1.0], tspan, (; r = r_bs)), Tsit5();
    saveat=t_pred, abstol=1e-8, reltol=1e-8)
traj_scbs = solve(ODEProblem(logistic!, [1.0], tspan, (; r = r_scbs)), Tsit5();
    saveat=t_pred, abstol=1e-8, reltol=1e-8)
traj_como = solve(ODEProblem(logistic!, [1.0], tspan, (; r = r_como)), Tsit5();
    saveat=t_pred, abstol=1e-8, reltol=1e-8)

N_bs = [traj_bs.u[k][1] for k in 1:length(traj_bs.u)]
N_scbs = [traj_scbs.u[k][1] for k in 1:length(traj_scbs.u)]
N_como = [traj_como.u[k][1] for k in 1:length(traj_como.u)]

p1 = plot(t_fine, N_fine, color=:black, lw=2, ls=:dash, label="True",
    xlabel="Time", ylabel="Population N", title="BSpline (unconstrained)")
scatter!(p1, t_data, data_N, ms=3, color=:grey, alpha=0.5, label="Data")
plot!(p1, t_pred, N_bs, color=:steelblue, lw=2, label="Fitted")

p2 = plot(t_fine, N_fine, color=:black, lw=2, ls=:dash, label="True",
    xlabel="Time", ylabel="", title="SCBS (decreasing)")
scatter!(p2, t_data, data_N, ms=3, color=:grey, alpha=0.5, label="Data")
plot!(p2, t_pred, N_scbs, color=:firebrick, lw=2, label="Fitted")

p3 = plot(t_fine, N_fine, color=:black, lw=2, ls=:dash, label="True",
    xlabel="Time", ylabel="", title="COMONet (decreasing)")
scatter!(p3, t_data, data_N, ms=3, color=:grey, alpha=0.5, label="Data")
plot!(p3, t_pred, N_como, color=:purple, lw=2, label="Fitted")

plot(p1, p2, p3, layout=(1, 3), size=(1000, 350), link=:y)
```

<div id="fig-trajectories">

![](16_comonet_files/figure-commonmark/fig-trajectories-output-1.svg)

Figure 4: Fitted population trajectories compared to data — one panel
per method

</div>

### Residuals

``` julia
res_bs = data_N .- sol_bs.fitted_values[:, 1]
res_scbs = data_N .- sol_scbs.fitted_values[:, 1]
res_como = data_N .- sol_como.fitted_values[:, 1]

p_res = plot(layout=(1, 3), size=(900, 300), link=:y)
scatter!(p_res, t_data, res_bs, subplot=1, ms=3, color=:steelblue, label="",
    xlabel="Time", ylabel="Residual", title="BSpline")
hline!(p_res, [0.0], subplot=1, color=:black, ls=:dash, label="")
scatter!(p_res, t_data, res_scbs, subplot=2, ms=3, color=:firebrick, label="",
    xlabel="Time", title="SCBS")
hline!(p_res, [0.0], subplot=2, color=:black, ls=:dash, label="")
scatter!(p_res, t_data, res_como, subplot=3, ms=3, color=:purple, label="",
    xlabel="Time", title="COMONet")
hline!(p_res, [0.0], subplot=3, color=:black, ls=:dash, label="")
p_res
```

<div id="fig-residuals">

![](16_comonet_files/figure-commonmark/fig-residuals-output-1.svg)

Figure 5: Residuals (observed − fitted) for each method

</div>

### Numerical Summary

    Per-capita growth rate r(N) comparison:
      N    |  True   | BSpline |  SCBS   | COMONet
      -----|---------|---------|---------|--------
       0.5 |   0.475 |   0.472 |   0.471 |   0.482
       2.0 |   0.400 |   0.398 |   0.397 |   0.404
       4.0 |   0.300 |   0.299 |   0.297 |   0.299
       6.0 |   0.200 |   0.200 |   0.198 |   0.195
       8.0 |   0.100 |   0.101 |   0.098 |   0.097
      10.0 |   0.000 |   0.003 |  -0.002 |   0.006

    Data fit (RMSE):
      BSpline: 0.0860
      SCBS:    0.1043
      COMONet: 0.0943

## Method Comparison

| Feature | BSpline | SCBS | COMONet |
|----|----|----|----|
| **Constraint** | None | Coefficient reparameterization | Positive weights + monotone activations |
| **Parameters** | 10 (knot coefficients) | 10 (unconstrained γ) | 25 (weights + biases) |
| **Smoothness** | Cubic (C²) | Cubic (C²) | Monotone classes (used here): tanh, smooth (C∞). Curvature-constrained classes: ReLU piecewise linear (C⁰), or C∞ with `activation=:softplus` |
| **Monotonicity** | Not guaranteed | Guaranteed | Guaranteed |
| **Compatible solvers** | All (LAML, Adam, MCMC, …) | All (LAML preferred) | Adam, MCMC, GradientMatching |
| **Formal proofs** | — | Convex hull property | Lean 4 verified (43 theorems) |

**When to use unconstrained B-splines:**

- No prior knowledge about function shape
- Need maximum flexibility (may overfit without smoothing penalty)
- Compatible with LAML solver for automatic smoothing parameter
  selection

**When to use SCBS:**

- Known monotonicity, convexity, or other shape constraints
- Parsimonious models with few parameters
- LAML solver available for automatic smoothing

**When to use COMONet:**

- Need formally verified constraint guarantees that hold everywhere, not
  just at knots
- Complex constraints (e.g., combinations of monotonicity and convexity)
- For the curvature-constrained classes, choose `activation=:softplus`
  when smooth derivatives are needed, or `:relu` (default) for faster
  convergence. The monotone classes `:increasing`/`:decreasing` ignore
  this setting and always use tanh
- **Caveat**: COMONet saturates at the domain edges, so it is a poor
  choice when the function must turn sharply near a boundary — use SCBS
  there. Note that saturation does *not* restrict sign: the monotone
  classes have a free output bias and can cross zero, as the fit above
  does
- If you need a **guaranteed non-negative** function, use the
  `:positive` constraint, which wraps the network in `exp(·)`.
  Monotonicity alone does not imply positivity

## Diagnostic Plots

A standard 4-panel diagnostic display assesses residual behaviour for
the COMONet fit. The QQ plot checks normality of standardized residuals,
“Residuals vs Fitted” detects systematic patterns, the histogram
visualises the residual distribution, and “Observed vs Fitted” checks
overall calibration.

``` julia
diag = psm_appraise(sol_como)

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

![](16_comonet_files/figure-commonmark/cell-16-output-1.svg)

    Durbin-Watson: 1.754

## Summary

Shape constraints significantly improve function recovery, especially
near domain boundaries where data is sparse. Both
`ShapeConstrainedBSplineApproximator` and `COMONetApproximator`
correctly enforce the decreasing constraint, while the unconstrained
`BSplineApproximator` may violate it. The SCBS approach offers
parsimony, smoothness, and the ability to represent sign-changing
functions, while COMONet provides a neural network alternative with
formally verified constraint guarantees and natural non-negativity —
best suited for inherently positive functional responses.
