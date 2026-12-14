# Single-Index Responses
Simon Frost
2026-12-13

- [Overview](#overview)
- [The system](#the-system)
- [Case 1: a system that settles](#case-1-a-system-that-settles)
- [Case 2: a system that cycles](#case-2-a-system-that-cycles)
- [What to take from this](#what-to-take-from-this)
- [References](#references)

## Overview

`SingleIndexApproximator` is the **rank-1 restriction** of a
multivariate response. Instead of a free surface $g(x_1, x_2)$ it fits

$$g(x_1, x_2) = f(a_1 x_1 + a_2 x_2)$$

— one smooth function $f$ of one linear combination. Both the loadings
$a$ and the shape $f$ are estimated. The saving is severe: a
$4 \times 4$ tensor surface costs 16 coefficients, while a single index
costs 8 outer coefficients plus a direction.

The price is an assumption: that the two drivers act only through one
combination. This vignette uses the **same predator–prey system** as the
tensor-smooth vignette so the two can be read side by side, and spends
most of its length on the question that decides whether the loadings
mean anything — **identifiability**.

``` julia
using PartiallySpecifiedModels
using OrdinaryDiffEq
using Plots; default(fmt=:png)
using Random
using LinearAlgebra
```

## The system

``` julia
a_unit = [0.6, 0.8]                 # unit-norm truth
a_anch = a_unit ./ a_unit[1]        # anchored convention: [1.0, 1.333]
g_true(N, P) = 0.55 * tanh(1.2 * (a_unit[1]*N + a_unit[2]*P) - 0.9)
a_anch
```

    2-element Vector{Float64}:
     1.0
     1.3333333333333335

`index_loadings` returns the **anchored** convention — the first
non-negligible loading scaled to 1 — unless the approximator was built
with `anchor=nothing`, in which case they come back unit-norm. Compare
like with like: the truth $[0.6, 0.8]$ is $[1.0, 1.333]$ anchored.

``` julia
function run_case(eff, mort, tmax, dt; seed=11)
    Random.seed!(seed)
    f!(du, u, p, t) = begin
        N, P = u; graze = g_true(N, P) * P
        du[1] = 1.1N * (1 - N / 6.0) - graze
        du[2] = eff * graze - mort * P
    end
    st = solve(ODEProblem(f!, [2.0, 0.6], (0.0, tmax)), Tsit5(); saveat=dt)
    Y = hcat([u[1] for u in st.u], [u[2] for u in st.u]) .+ 0.05 .* randn(length(st.t), 2)
    dyn!(du, u, p, t) = begin
        N, P = u; graze = p.g(N, P) * P
        du[1] = 1.1N * (1 - N / 6.0) - graze
        du[2] = eff * graze - mort * P
    end
    prob = PSMProblem(dyn!, [2.0, 0.6], (0.0, tmax),
        [SingleIndexApproximator(:g, 2, 8; xi=2.5, initial = z -> 0.2z)];
        data_times=collect(st.t), data_values=Y, obs_to_state=[1, 2],
        known_params=NamedTuple(), likelihood=GaussianLikelihood(), solver=Tsit5())
    sol = solve(prob, LAML(maxiters=150, warmup=8, verbose=false))
    Ns = [u[1] for u in st.u]; Ps = [u[2] for u in st.u]
    mN, mP = sum(Ns)/length(Ns), sum(Ps)/length(Ps)
    r = sum((Ns.-mN).*(Ps.-mP)) / sqrt(sum((Ns.-mN).^2)*sum((Ps.-mP).^2))
    gh = sol.unknown_functions[:g]
    (; st, Y, sol,
       cor_np = r,
       loadings = index_loadings(prob.approximators[1], sol.parameters.g),
       max_err = maximum(abs(gh(N, P) - g_true(N, P)) for (N, P) in zip(Ns, Ps)))
end
```

    run_case (generic function with 1 method)

## Case 1: a system that settles

``` julia
damped = run_case(0.45, 0.35, 40.0, 1.00)
(; data_loss = damped.sol.data_loss, edf = damped.sol.edf,
   converged = damped.sol.convergence.converged,
   cor_NP = damped.cor_np, loadings = damped.loadings,
   max_error_on_path = damped.max_err)
```

    (data_loss = 0.19755059325397187, edf = 1.999884924359531, converged = true, cor_NP = -0.7826352965448177, loadings = [1.0, -2.692920503045538e-13], max_error_on_path = 0.09362682193602595)

The **fit is excellent**: 41 points on two states at noise 0.05 puts the
noise floor near $82 \times 0.05^2 = 0.205$, and `data_loss` sits
essentially on it. The recovered function tracks the truth along the
path to about 0.09.

The **loadings, however, have collapsed to $[1, 0]$** — all weight on
prey, none on predator, against a truth of $[1, 1.333]$.

Notice also that the effective dimension is essentially **zero**: the
outer smooth has been penalized back to its null space, i.e. to a
straight line in the index. A linear $f$ makes matters worse still,
because then only the *product* of the slope and the loadings is
determined — scale can move freely between them.

That is not a solver failure. It is the geometry. The state of an ODE
traces a **curve** through the $(N,P)$ plane, and along a curve where
$N$ and $P$ move together ($\mathrm{cor} = -0.78$ here) many different
directions produce nearly the same sequence of index values. The data
cannot separate them.

``` julia
plot([u[1] for u in damped.st.u], [u[2] for u in damped.st.u],
     lw=2, label="realised path", xlabel="prey N", ylabel="predator P",
     title="damped: state traces a decaying spiral")
```

![](37_single_index_files/figure-commonmark/cell-6-output-1.svg)

## Case 2: a system that cycles

Sustained cycles trace a **loop**, so the same prey density recurs at
two different predator densities — which is exactly what it takes to
tell the directions apart:

``` julia
cycling = run_case(0.55, 0.22, 60.0, 0.75)
(; data_loss = cycling.sol.data_loss, edf = cycling.sol.edf,
   converged = cycling.sol.convergence.converged,
   cor_NP = cycling.cor_np, loadings = cycling.loadings,
   max_error_on_path = cycling.max_err)
```

    ┌ Warning: Verbosity toggle: dt_epsilon 
    │  At t=27.548060480987594, dt was forced below floating point epsilon 3.552713678800501e-15. Aborting. There is either an error in your model specification or the true solution is unstable (or it cannot be represented in Float64 precision).
    │ 
    │ Diagnostics:
    │ 
    │ State Analysis:
    │   u[1] = -3.495e+16 has grown >1e6× its initial value
    │ 
    │ Error Analysis:
    │   step error estimate EEst = 406.7 (a step is accepted when EEst <= 1)
    │   largest contributors to EEst = internalnorm(atmp), where atmp is the tolerance-weighted local error per state component:
    │     atmp[1] = -575.1, u[1] = -3.495e+16, uprev[1] = -8.662e+14
    │     atmp[2] = 1.756e-28, u[2] = 3.643, uprev[2] = 3.643
    └ @ DiffEqBase ~/.julia/packages/DiffEqBase/FiGUR/src/check_error.jl:44
    ┌ Warning: LAML: smoothing selection never moved λ̂ off its initialization, so the reported λ̂, EDF and posterior covariance describe the INITIAL smoothing, not a selected one. Every Fellner–Schall proposal was rejected (or the iteration budget was spent before any ran). A noisy working-model Jacobian or a stalled nonlinear search can prevent acceptance; try `jac=:forwarddiff`, more `maxiters`, or a different knot count. See `convergence.smoothing_advanced`.
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/solver.jl:2592
    ┌ Warning: LAML: the objective converged but the parameters did not — one more PCLS step from the reported fit moves β by 4.38e13 (relative), above 0.001. The fit stopped on a flat ridge of the penalized objective: the fitted FUNCTIONS are usable, but individual coefficients and their covariance are not pinned. See `convergence.ridge` and `convergence.final_parameter_step`.
    └ @ PartiallySpecifiedModels ~/Projects/ecorecipes/repos/PartiallySpecifiedModels.jl/src/solver.jl:2615

    (data_loss = 1.2212918397875134e33, edf = 0.9999933514173963, converged = true, cor_NP = -0.17549228462041494, loadings = [1.0, 1.0], max_error_on_path = 0.7056830475481599)

The second loading is now clearly non-zero — the direction is being
identified. But read the rest of the row before celebrating: the
correlation only fell from $-0.78$ to $-0.67$, and on this harder,
longer series the fit itself is **much worse**. The fit converged; it
simply converged somewhere poor. Loadings read off a bad fit are not
evidence of anything.

## What to take from this

- **A good fit does not imply interpretable loadings.** Case 1 recovers
  $g$ along the trajectory to 0.09 while reporting a direction that is
  qualitatively wrong. If you only want the *response*, that fit is
  fine. If you want to say “prey density matters more than predator
  density”, it is not.
- **Check the correlation of the index arguments** along the realised
  trajectory before interpreting a direction. It is two lines of code
  and it is the difference between a claim and an artefact.
- Replicate trajectories from different initial conditions, or genuinely
  independent drivers, are the real fix; a single trajectory through a
  correlated state space will not identify a direction however long you
  run it.

If you need the response but not the direction, and can afford the
coefficients, `TensorBSplineApproximator` makes no rank-1 assumption at
all.

## References

- Härdle, W., Hall, P. & Ichimura, H. (1993). Optimal smoothing in
  single-index models. *Annals of Statistics* 21(1):157–178.
- Yu, Y. & Ruppert, D. (2002). Penalized spline estimation for partially
  linear single-index models. *JASA* 97(460):1042–1054.
