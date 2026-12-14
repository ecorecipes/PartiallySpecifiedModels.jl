# Chemostat Dynamics: Recovering Microbial Growth Kinetics
Simon Frost
2026-12-13

- [Overview](#overview)
- [Setup](#setup)
- [The Chemostat Model](#the-chemostat-model)
  - [Visualise Monod kinetics](#visualise-monod-kinetics)
  - [Generate data](#generate-data)
- [Define and Fit the PSM](#define-and-fit-the-psm)
  - [LAML fit](#laml-fit)
  - [RodeoSolver fit (with
    uncertainty)](#rodeosolver-fit-with-uncertainty)
- [Results](#results)
  - [Fitted trajectories](#fitted-trajectories)
  - [Recovered growth kinetics](#recovered-growth-kinetics)
- [Residual Diagnostics](#residual-diagnostics)
- [Substrate Inhibition: What If Monod Is
  Wrong?](#substrate-inhibition-what-if-monod-is-wrong)
- [Diagnostic Plots](#diagnostic-plots)
- [Key Takeaways](#key-takeaways)

## Overview

The **chemostat** is a fundamental model in microbial ecology and
biotechnology. In a continuous-flow bioreactor, microorganisms grow on a
limiting substrate. The specific growth rate $\mu(S)$ — how fast
microbes grow as a function of substrate concentration — is a key
unknown quantity.

The classical **Monod kinetics** assumes
$\mu(S) = \mu_{\max} S / (K_s + S)$, analogous to Michaelis–Menten
enzyme kinetics. However, in practice:

- Substrate inhibition may cause growth to decline at high $S$
- Multiple limiting substrates may create more complex dependencies
- Overflow metabolism or maintenance requirements may alter the
  relationship

A PSM approach lets us **estimate $\mu(S)$ directly from time series
data**, without assuming a specific functional form.

## Setup

``` julia
using PartiallySpecifiedModels
using PartiallySpecifiedModels: solve
using OrdinaryDiffEq
using Plots
using Statistics
using Random
Random.seed!(42)
```

    TaskLocalRNG()

## The Chemostat Model

$$
\begin{aligned}
\frac{dS}{dt} &= D(S_{\text{in}} - S) - \frac{\mu(S) \cdot X}{Y} \\
\frac{dX}{dt} &= \mu(S) \cdot X - D \cdot X
\end{aligned}
$$

where:

| Parameter       | Description                  | Value       |
|-----------------|------------------------------|-------------|
| $D$             | Dilution rate                | 0.3 h⁻¹     |
| $S_{\text{in}}$ | Feed substrate concentration | 10 g/L      |
| $Y$             | Yield coefficient            | 0.5 g/g     |
| $\mu(S)$        | Specific growth rate         | **Unknown** |

The true growth kinetics follow Monod:
$\mu(S) = \frac{\mu_{\max} S}{K_s + S} = \frac{S}{2 + S}$ with
$\mu_{\max} = 1.0$ h⁻¹ and $K_s = 2.0$ g/L.

### Visualise Monod kinetics

``` julia
S_grid = range(0, 12, length=200)
μ_true = [S / (2.0 + S) for S in S_grid]

plot(S_grid, μ_true, lw=3, color=:black,
     xlabel="Substrate S (g/L)", ylabel="μ(S) (h⁻¹)",
     title="True Monod growth kinetics",
     label="μ(S) = S/(2+S)", legend=:bottomright)
hline!([1.0], ls=:dot, color=:gray, label="μmax = 1.0")
vline!([2.0], ls=:dot, color=:gray, label="Ks = 2.0")
```

![](10_chemostat_files/figure-commonmark/cell-3-output-1.svg)

### Generate data

We simulate a chemostat experiment: starting with high substrate and low
biomass, the system approaches a steady state as the microbes consume
the substrate.

``` julia
function chemo_true!(du, u, p, t)
    S, X = u
    μ = 1.0 * S / (2.0 + S)
    du[1] = 0.3 * (10.0 - S) - μ * X / 0.5
    du[2] = μ * X - 0.3 * X
end

u0 = [10.0, 0.5]
tspan = (0.0, 30.0)
sol_ode = OrdinaryDiffEq.solve(ODEProblem(chemo_true!, u0, tspan), Tsit5(), saveat=0.5)

data_t = sol_ode.t
σ_S, σ_X = 0.3, 0.1
data = max.(hcat(sol_ode[1,:], sol_ode[2,:]) .+
            hcat(σ_S .* randn(length(data_t)), σ_X .* randn(length(data_t))), 0.01)

p1 = plot(sol_ode.t, sol_ode[1,:], label="True S", lw=2, color=:purple, ls=:dash)
scatter!(p1, data_t, data[:, 1], label="S (obs)", ms=3, alpha=0.6, color=:purple)
p2 = plot(sol_ode.t, sol_ode[2,:], label="True X", lw=2, color=:teal, ls=:dash)
scatter!(p2, data_t, data[:, 2], label="X (obs)", ms=3, alpha=0.6, color=:teal)
plot(p1, p2, layout=(1, 2), size=(800, 350),
     xlabel="Time (h)", ylabel="Concentration (g/L)")
```

![](10_chemostat_files/figure-commonmark/cell-4-output-1.svg)

## Define and Fit the PSM

``` julia
function chemostat!(du, u, p, t)
    S, X = u
    μ_val = p.μ(max(S, 0.01))
    du[1] = 0.3 * (10.0 - S) - max(μ_val, 0.0) * X / 0.5
    du[2] = max(μ_val, 0.0) * X - 0.3 * X
end

approx_μ = BSplineApproximator(:μ, (0.0, 12.0), 8; initial=S -> 0.5*S/(2.0+S))

prob = PSMProblem(chemostat!, u0, tspan, [approx_μ];
    data_times=data_t, data_values=data,
    obs_to_state=[1, 2],
    known_params=(D=0.3, Sin=10.0, Y=0.5),
    solver=Tsit5())
```

    PSMProblem{typeof(chemostat!), Vector{Float64}, GaussianLikelihood, Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}}(chemostat!, [10.0, 0.5], (0.0, 30.0), BSplineApproximator[BSplineApproximator(:μ, (0.0, 12.0), 8, var"#5#6"())], [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5  …  25.5, 26.0, 26.5, 27.0, 27.5, 28.0, 28.5, 29.0, 29.5, 30.0], [9.890992755564467 0.49480188331659125; 9.632637153300509 0.6972316752750721; … ; 0.8887669549404391 4.425115965910083; 0.5675476653901722 4.555125423173048], [1.0 1.0; 1.0 1.0; … ; 1.0 1.0; 1.0 1.0], [1, 2], (D = 0.3, Sin = 10.0, Y = 0.5), GaussianLikelihood(), Tsit5{typeof(OrdinaryDiffEqCore.trivial_limiter!), typeof(OrdinaryDiffEqCore.trivial_limiter!), FastBroadcast.Serial}(OrdinaryDiffEqCore.trivial_limiter!, OrdinaryDiffEqCore.trivial_limiter!, FastBroadcast.Serial()), Dict{Symbol, Any}(), false, Float64[], nothing, nothing, Int64[])

### LAML fit

``` julia
sol_laml = solve(prob, LAML(maxiters=200, verbose=true))
println("Data loss: ", round(sol_laml.data_loss, digits=2))
println("EDF: ", round(sol_laml.edf, digits=2))
```

    IRLS+LAML: 8 params, 122 data, 1 smooth terms
    Initial θ: [3.658e-5]
    Iter 0: obj=722.935, SS=1445.86, θ=[3.66e-5], step=init
    Iter 1: obj=668.111, SS=1336.19, θ=[3.66e-5], step=accept_new
    Iter 2: obj=620.412, SS=1240.78, θ=[3.66e-5], step=accept_new
    Iter 3: obj=580.555, SS=1161.07, θ=[3.66e-5], step=accept_new
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=9.514e-02 λ = [1.341e-5]
    LAML-FS iter 2: σ̂²=7.960e-02 λ = [3.121e-6]
    LAML-FS iter 3: σ̂²=5.988e-02 λ = [7.245e-7]
    LAML-FS iter 4: σ̂²=4.777e-02 λ = [3.401e-7]
    LAML-FS iter 5: σ̂²=4.498e-02 λ = [2.877e-7]
    LAML-FS iter 10: σ̂²=4.451e-02 λ = [2.797e-7]
    LAML-FS iter 11: σ̂²=4.451e-02 λ = [2.797e-7]
    LAML-FS converged at iteration 11
    LAML-Newton iter 1: V=1.482744e+02 |grad|=3.895e-07
    Iter 4: obj=547.957, SS=1095.91, θ=[2.8e-7], step=prefer_old (deferred 1)
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=1.581e-01 λ = [1.739e-5]
    LAML-FS iter 2: σ̂²=1.423e-01 λ = [5.489e-6]
    LAML-FS iter 3: σ̂²=1.197e-01 λ = [1.403e-6]
    LAML-FS iter 4: σ̂²=9.510e-02 λ = [4.531e-7]
    LAML-FS iter 5: σ̂²=8.384e-02 λ = [2.91e-7]
    LAML-FS iter 10: σ̂²=8.102e-02 λ = [2.616e-7]
    LAML-FS iter 13: σ̂²=8.102e-02 λ = [2.616e-7]
    LAML-FS converged at iteration 13
    LAML-Newton iter 1: V=1.121226e+02 |grad|=6.773e-08
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=1.747e-01 λ = [2.171e-5]
    LAML-FS iter 2: σ̂²=1.643e-01 λ = [9.476e-6]
    LAML-FS iter 3: σ̂²=1.509e-01 λ = [3.39e-6]
    LAML-FS iter 4: σ̂²=1.315e-01 λ = [1.052e-6]
    LAML-FS iter 5: σ̂²=1.121e-01 λ = [4.368e-7]
    LAML-FS iter 10: σ̂²=1.009e-01 λ = [2.84e-7]
    LAML-FS iter 14: σ̂²=1.009e-01 λ = [2.84e-7]
    LAML-FS converged at iteration 14
    LAML-Newton iter 1: V=9.916364e+01 |grad|=2.887e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=1.728e-01 λ = [2.773e-5]
    LAML-FS iter 2: σ̂²=1.675e-01 λ = [1.673e-5]
    LAML-FS iter 3: σ̂²=1.618e-01 λ = [9.192e-6]
    LAML-FS iter 4: σ̂²=1.541e-01 λ = [4.258e-6]
    LAML-FS iter 5: σ̂²=1.423e-01 λ = [1.643e-6]
    LAML-FS iter 10: σ̂²=1.104e-01 λ = [3.099e-7]
    LAML-FS iter 17: σ̂²=1.103e-01 λ = [3.09e-7]
    LAML-FS converged at iteration 17
    LAML-Newton iter 1: V=9.406323e+01 |grad|=2.568e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=1.551e-01 λ = [3.681e-5]
    LAML-FS iter 2: σ̂²=1.537e-01 λ = [3.049e-5]
    LAML-FS iter 3: σ̂²=1.523e-01 λ = [2.528e-5]
    LAML-FS iter 4: σ̂²=1.510e-01 λ = [2.063e-5]
    LAML-FS iter 5: σ̂²=1.495e-01 λ = [1.627e-5]
    LAML-FS iter 10: σ̂²=1.271e-01 λ = [1.105e-6]
    LAML-FS iter 20: σ̂²=1.084e-01 λ = [3.443e-7]
    LAML-FS iter 23: σ̂²=1.084e-01 λ = [3.443e-7]
    LAML-FS converged at iteration 23
    LAML-Newton iter 1: V=9.552022e+01 |grad|=2.168e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=1.273e-01 λ = [5.206e-5]
    LAML-FS iter 2: σ̂²=1.279e-01 λ = [5.754e-5]
    LAML-FS iter 3: σ̂²=1.284e-01 λ = [6.148e-5]
    LAML-FS iter 4: σ̂²=1.287e-01 λ = [6.404e-5]
    LAML-FS iter 5: σ̂²=1.289e-01 λ = [6.559e-5]
    LAML-FS iter 10: σ̂²=1.291e-01 λ = [6.752e-5]
    LAML-FS iter 20: σ̂²=1.291e-01 λ = [6.763e-5]
    LAML-FS iter 22: σ̂²=1.291e-01 λ = [6.763e-5]
    LAML-FS converged at iteration 22
    LAML-Newton iter 1: V=9.889876e+01 |grad|=1.148e-06
    LAML-Newton iter 2: V=9.889876e+01 |grad|=5.743e-07
    LAML init: ρ = [-9.602]
    LAML-FS iter 1: σ̂²=9.676e-02 λ = [9.425e-5]
    LAML-FS iter 2: σ̂²=9.770e-02 λ = [0.0001049]
    LAML-FS iter 3: σ̂²=9.804e-02 λ = [0.0001076]
    LAML-FS iter 4: σ̂²=9.813e-02 λ = [0.0001081]
    LAML-FS iter 5: σ̂²=9.815e-02 λ = [0.0001083]
    LAML-FS iter 10: σ̂²=9.815e-02 λ = [0.0001083]
    LAML-FS converged at iteration 10
    LAML-Newton iter 1: V=1.164996e+02 |grad|=2.155e-07
    Iter 10: obj=440.099, SS=876.702, θ=[0.000108], step=prefer_old (deferred 2)
    LAML init: ρ = [-9.131]
    LAML-FS iter 1: σ̂²=6.608e-02 λ = [9.38e-5]
    LAML-FS iter 2: σ̂²=6.571e-02 λ = [9.187e-5]
    LAML-FS iter 3: σ̂²=6.566e-02 λ = [9.156e-5]
    LAML-FS iter 4: σ̂²=6.566e-02 λ = [9.151e-5]
    LAML-FS iter 5: σ̂²=6.565e-02 λ = [9.15e-5]
    LAML-FS iter 8: σ̂²=6.565e-02 λ = [9.15e-5]
    LAML-FS converged at iteration 8
    LAML-Newton iter 1: V=1.404178e+02 |grad|=1.632e-07
    LAML init: ρ = [-9.299]
    LAML-FS iter 1: σ̂²=4.710e-02 λ = [4.004e-5]
    LAML-FS iter 2: σ̂²=4.466e-02 λ = [3.014e-5]
    LAML-FS iter 3: σ̂²=4.407e-02 λ = [2.706e-5]
    LAML-FS iter 4: σ̂²=4.387e-02 λ = [2.594e-5]
    LAML-FS iter 5: σ̂²=4.380e-02 λ = [2.55e-5]
    LAML-FS iter 10: σ̂²=4.375e-02 λ = [2.522e-5]
    LAML-FS iter 16: σ̂²=4.375e-02 λ = [2.522e-5]
    LAML-FS converged at iteration 16
    LAML-Newton iter 1: V=1.620437e+02 |grad|=6.964e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=3.928e-02 λ = [1.477e-5]
    LAML-FS iter 2: σ̂²=3.564e-02 λ = [9.821e-6]
    LAML-FS iter 3: σ̂²=3.488e-02 λ = [8.927e-6]
    LAML-FS iter 4: σ̂²=3.473e-02 λ = [8.766e-6]
    LAML-FS iter 5: σ̂²=3.471e-02 λ = [8.736e-6]
    LAML-FS iter 10: σ̂²=3.470e-02 λ = [8.73e-6]
    LAML-FS converged at iteration 10
    LAML-Newton iter 1: V=1.735690e+02 |grad|=2.932e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=4.408e-02 λ = [1.114e-5]
    LAML-FS iter 2: σ̂²=3.780e-02 λ = [6.341e-6]
    LAML-FS iter 3: σ̂²=3.655e-02 λ = [5.465e-6]
    LAML-FS iter 4: σ̂²=3.630e-02 λ = [5.275e-6]
    LAML-FS iter 5: σ̂²=3.624e-02 λ = [5.231e-6]
    LAML-FS iter 10: σ̂²=3.622e-02 λ = [5.218e-6]
    LAML-FS iter 12: σ̂²=3.622e-02 λ = [5.218e-6]
    LAML-FS converged at iteration 12
    LAML-Newton iter 1: V=1.699825e+02 |grad|=1.900e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=5.410e-02 λ = [1.109e-5]
    LAML-FS iter 2: σ̂²=4.626e-02 λ = [5.811e-6]
    LAML-FS iter 3: σ̂²=4.435e-02 λ = [4.468e-6]
    LAML-FS iter 4: σ̂²=4.376e-02 λ = [3.982e-6]
    LAML-FS iter 5: σ̂²=4.352e-02 λ = [3.774e-6]
    LAML-FS iter 10: σ̂²=4.333e-02 λ = [3.596e-6]
    LAML-FS iter 20: σ̂²=4.332e-02 λ = [3.591e-6]
    LAML-FS iter 21: σ̂²=4.332e-02 λ = [3.591e-6]
    LAML-FS converged at iteration 21
    LAML-Newton iter 1: V=1.586582e+02 |grad|=6.528e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=6.484e-02 λ = [1.238e-5]
    LAML-FS iter 2: σ̂²=5.684e-02 λ = [6.345e-6]
    LAML-FS iter 3: σ̂²=5.434e-02 λ = [4.461e-6]
    LAML-FS iter 4: σ̂²=5.330e-02 λ = [3.65e-6]
    LAML-FS iter 5: σ̂²=5.277e-02 λ = [3.231e-6]
    LAML-FS iter 10: σ̂²=5.204e-02 λ = [2.661e-6]
    LAML-FS iter 20: σ̂²=5.195e-02 λ = [2.591e-6]
    LAML-FS iter 30: σ̂²=5.195e-02 λ = [2.589e-6]
    LAML-Newton iter 1: V=1.473947e+02 |grad|=6.383e-06
    LAML-Newton iter 2: V=1.473947e+02 |grad|=2.797e-08
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=7.246e-02 λ = [1.48e-5]
    LAML-FS iter 2: σ̂²=6.598e-02 λ = [8.181e-6]
    LAML-FS iter 3: σ̂²=6.358e-02 λ = [5.504e-6]
    LAML-FS iter 4: σ̂²=6.219e-02 λ = [4.165e-6]
    LAML-FS iter 5: σ̂²=6.130e-02 λ = [3.406e-6]
    LAML-FS iter 10: σ̂²=5.958e-02 λ = [2.201e-6]
    LAML-FS iter 20: σ̂²=5.918e-02 λ = [1.966e-6]
    LAML-FS iter 30: σ̂²=5.916e-02 λ = [1.957e-6]
    LAML-Newton iter 1: V=1.395285e+02 |grad|=1.435e-04
    LAML-Newton iter 2: V=1.395285e+02 |grad|=1.389e-04
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=7.503e-02 λ = [1.583e-5]
    LAML-FS iter 2: σ̂²=6.915e-02 λ = [9.358e-6]
    LAML-FS iter 3: σ̂²=6.706e-02 λ = [6.587e-6]
    LAML-FS iter 4: σ̂²=6.583e-02 λ = [5.105e-6]
    LAML-FS iter 5: σ̂²=6.500e-02 λ = [4.215e-6]
    LAML-FS iter 10: σ̂²=6.318e-02 λ = [2.631e-6]
    LAML-FS iter 20: σ̂²=6.256e-02 λ = [2.213e-6]
    LAML-FS iter 30: σ̂²=6.251e-02 λ = [2.183e-6]
    LAML-Newton iter 1: V=1.366739e+02 |grad|=6.471e-04
    LAML-Newton iter 2: V=1.366739e+02 |grad|=2.039e-08
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=7.663e-02 λ = [1.698e-5]
    LAML-FS iter 2: σ̂²=7.142e-02 λ = [1.076e-5]
    LAML-FS iter 3: σ̂²=6.969e-02 λ = [8.002e-6]
    LAML-FS iter 4: σ̂²=6.868e-02 λ = [6.442e-6]
    LAML-FS iter 5: σ̂²=6.798e-02 λ = [5.452e-6]
    LAML-FS iter 10: σ̂²=6.629e-02 λ = [3.472e-6]
    LAML-FS iter 20: σ̂²=6.550e-02 λ = [2.767e-6]
    LAML-FS iter 30: σ̂²=6.540e-02 λ = [2.681e-6]
    LAML-Newton iter 1: V=1.346759e+02 |grad|=2.285e-03
    LAML-Newton iter 2: V=1.346759e+02 |grad|=9.869e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=7.732e-02 λ = [1.824e-5]
    LAML-FS iter 2: σ̂²=7.279e-02 λ = [1.24e-5]
    LAML-FS iter 3: σ̂²=7.141e-02 λ = [9.784e-6]
    LAML-FS iter 4: σ̂²=7.065e-02 λ = [8.273e-6]
    LAML-FS iter 5: σ̂²=7.013e-02 λ = [7.283e-6]
    LAML-FS iter 10: σ̂²=6.886e-02 λ = [5.116e-6]
    LAML-FS iter 20: σ̂²=6.814e-02 λ = [4.119e-6]
    LAML-FS iter 30: σ̂²=6.799e-02 λ = [3.928e-6]
    LAML-Newton iter 1: V=1.334829e+02 |grad|=4.697e-03
    LAML-Newton iter 2: V=1.334830e+02 |grad|=5.879e-06
    Iter 20: obj=341.727, SS=683.404, θ=[3.87e-6], step=accept_new
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=7.725e-02 λ = [1.958e-5]
    LAML-FS iter 2: σ̂²=7.336e-02 λ = [1.419e-5]
    LAML-FS iter 3: σ̂²=7.229e-02 λ = [1.187e-5]
    LAML-FS iter 4: σ̂²=7.174e-02 λ = [1.056e-5]
    LAML-FS iter 5: σ̂²=7.140e-02 λ = [9.719e-6]
    LAML-FS iter 10: σ̂²=7.069e-02 λ = [7.973e-6]
    LAML-FS iter 20: σ̂²=7.039e-02 λ = [7.27e-6]
    LAML-FS iter 30: σ̂²=7.034e-02 λ = [7.164e-6]
    LAML-Newton iter 1: V=1.330465e+02 |grad|=1.123e-03
    LAML-Newton iter 2: V=1.330465e+02 |grad|=2.281e-06
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=7.661e-02 λ = [2.096e-5]
    LAML-FS iter 2: σ̂²=7.329e-02 λ = [1.605e-5]
    LAML-FS iter 3: σ̂²=7.246e-02 λ = [1.407e-5]
    LAML-FS iter 4: σ̂²=7.209e-02 λ = [1.305e-5]
    LAML-FS iter 5: σ̂²=7.188e-02 λ = [1.245e-5]
    LAML-FS iter 10: σ̂²=7.156e-02 λ = [1.148e-5]
    LAML-FS iter 20: σ̂²=7.150e-02 λ = [1.132e-5]
    LAML-FS iter 30: σ̂²=7.150e-02 λ = [1.131e-5]
    LAML-Newton iter 1: V=1.332541e+02 |grad|=8.018e-06
    LAML-Newton iter 2: V=1.332541e+02 |grad|=3.691e-08
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=7.546e-02 λ = [2.244e-5]
    LAML-FS iter 2: σ̂²=7.265e-02 λ = [1.801e-5]
    LAML-FS iter 3: σ̂²=7.201e-02 λ = [1.64e-5]
    LAML-FS iter 4: σ̂²=7.176e-02 λ = [1.566e-5]
    LAML-FS iter 5: σ̂²=7.164e-02 λ = [1.529e-5]
    LAML-FS iter 10: σ̂²=7.152e-02 λ = [1.489e-5]
    LAML-FS iter 20: σ̂²=7.151e-02 λ = [1.487e-5]
    LAML-FS iter 22: σ̂²=7.151e-02 λ = [1.487e-5]
    LAML-FS converged at iteration 22
    LAML-Newton iter 1: V=1.340050e+02 |grad|=1.134e-06
    LAML-Newton iter 2: V=1.340050e+02 |grad|=8.154e-10
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=6.964e-02 λ = [2.696e-5]
    LAML-FS iter 2: σ̂²=6.801e-02 λ = [2.391e-5]
    LAML-FS iter 3: σ̂²=6.772e-02 λ = [2.32e-5]
    LAML-FS iter 4: σ̂²=6.765e-02 λ = [2.301e-5]
    LAML-FS iter 5: σ̂²=6.763e-02 λ = [2.296e-5]
    LAML-FS iter 10: σ̂²=6.762e-02 λ = [2.294e-5]
    LAML-FS iter 11: σ̂²=6.762e-02 λ = [2.294e-5]
    LAML-FS converged at iteration 11
    LAML-Newton iter 1: V=1.390178e+02 |grad|=5.021e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=6.219e-02 λ = [3.254e-5]
    LAML-FS iter 2: σ̂²=6.137e-02 λ = [3.055e-5]
    LAML-FS iter 3: σ̂²=6.124e-02 λ = [3.018e-5]
    LAML-FS iter 4: σ̂²=6.122e-02 λ = [3.011e-5]
    LAML-FS iter 5: σ̂²=6.121e-02 λ = [3.009e-5]
    LAML-FS iter 9: σ̂²=6.121e-02 λ = [3.009e-5]
    LAML-FS converged at iteration 9
    LAML-Newton iter 1: V=1.463710e+02 |grad|=2.609e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=5.468e-02 λ = [3.858e-5]
    LAML-FS iter 2: σ̂²=5.437e-02 λ = [3.773e-5]
    LAML-FS iter 3: σ̂²=5.433e-02 λ = [3.761e-5]
    LAML-FS iter 4: σ̂²=5.432e-02 λ = [3.76e-5]
    LAML-FS iter 5: σ̂²=5.432e-02 λ = [3.759e-5]
    LAML-FS iter 8: σ̂²=5.432e-02 λ = [3.759e-5]
    LAML-FS converged at iteration 8
    LAML-Newton iter 1: V=1.547361e+02 |grad|=4.073e-08
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=4.192e-02 λ = [4.529e-5]
    LAML-FS iter 2: σ̂²=4.191e-02 λ = [4.522e-5]
    LAML-FS iter 3: σ̂²=4.191e-02 λ = [4.517e-5]
    LAML-FS iter 4: σ̂²=4.191e-02 λ = [4.513e-5]
    LAML-FS iter 5: σ̂²=4.191e-02 λ = [4.511e-5]
    LAML-FS iter 10: σ̂²=4.191e-02 λ = [4.507e-5]
    LAML-FS iter 20: σ̂²=4.191e-02 λ = [4.506e-5]
    LAML-FS iter 21: σ̂²=4.191e-02 λ = [4.506e-5]
    LAML-FS converged at iteration 21
    LAML-Newton iter 1: V=1.795267e+02 |grad|=8.659e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=5.145e-02 λ = [3.265e-5]
    LAML-FS iter 2: σ̂²=5.087e-02 λ = [2.616e-5]
    LAML-FS iter 3: σ̂²=5.051e-02 λ = [2.261e-5]
    LAML-FS iter 4: σ̂²=5.028e-02 λ = [2.06e-5]
    LAML-FS iter 5: σ̂²=5.014e-02 λ = [1.944e-5]
    LAML-FS iter 10: σ̂²=4.995e-02 λ = [1.791e-5]
    LAML-FS iter 20: σ̂²=4.993e-02 λ = [1.779e-5]
    LAML-FS iter 27: σ̂²=4.993e-02 λ = [1.779e-5]
    LAML-FS converged at iteration 27
    LAML-Newton iter 1: V=1.681756e+02 |grad|=6.183e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=4.879e-02 λ = [1.327e-5]
    LAML-FS iter 2: σ̂²=4.417e-02 λ = [6.782e-6]
    LAML-FS iter 3: σ̂²=4.255e-02 λ = [5.002e-6]
    LAML-FS iter 4: σ̂²=4.198e-02 λ = [4.376e-6]
    LAML-FS iter 5: σ̂²=4.175e-02 λ = [4.129e-6]
    LAML-FS iter 10: σ̂²=4.160e-02 λ = [3.957e-6]
    LAML-FS iter 18: σ̂²=4.159e-02 λ = [3.955e-6]
    LAML-FS converged at iteration 18
    LAML-Newton iter 1: V=1.737409e+02 |grad|=7.848e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=4.542e-02 λ = [1.923e-5]
    LAML-FS iter 2: σ̂²=4.336e-02 λ = [1.438e-5]
    LAML-FS iter 3: σ̂²=4.289e-02 λ = [1.344e-5]
    LAML-FS iter 4: σ̂²=4.280e-02 λ = [1.325e-5]
    LAML-FS iter 5: σ̂²=4.278e-02 λ = [1.322e-5]
    LAML-FS iter 10: σ̂²=4.277e-02 λ = [1.321e-5]
    LAML-FS converged at iteration 10
    LAML-Newton iter 1: V=1.735206e+02 |grad|=2.762e-07
    Iter 30: obj=4.92137, SS=9.76209, θ=[1.32e-5], step=accept_new
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=4.359e-02 λ = [2.661e-5]
    LAML-FS iter 2: σ̂²=4.262e-02 λ = [2.288e-5]
    LAML-FS iter 3: σ̂²=4.240e-02 λ = [2.211e-5]
    LAML-FS iter 4: σ̂²=4.236e-02 λ = [2.195e-5]
    LAML-FS iter 5: σ̂²=4.235e-02 λ = [2.191e-5]
    LAML-FS iter 10: σ̂²=4.234e-02 λ = [2.19e-5]
    LAML-FS converged at iteration 10
    LAML-Newton iter 1: V=1.750033e+02 |grad|=2.623e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=4.286e-02 λ = [4.019e-5]
    LAML-FS iter 2: σ̂²=4.269e-02 λ = [3.91e-5]
    LAML-FS iter 3: σ̂²=4.266e-02 λ = [3.887e-5]
    LAML-FS iter 4: σ̂²=4.265e-02 λ = [3.883e-5]
    LAML-FS iter 5: σ̂²=4.265e-02 λ = [3.882e-5]
    LAML-FS iter 9: σ̂²=4.265e-02 λ = [3.881e-5]
    LAML-FS converged at iteration 9
    LAML-Newton iter 1: V=1.754285e+02 |grad|=1.960e-07
    LAML init: ρ = [-10.0]
    LAML-FS iter 1: σ̂²=4.107e-02 λ = [6.332e-5]
    LAML-FS iter 2: σ̂²=4.141e-02 λ = [6.837e-5]
    LAML-FS iter 3: σ̂²=4.149e-02 λ = [6.967e-5]
    LAML-FS iter 4: σ̂²=4.152e-02 λ = [7.0e-5]
    LAML-FS iter 5: σ̂²=4.152e-02 λ = [7.008e-5]
    LAML-FS iter 10: σ̂²=4.152e-02 λ = [7.011e-5]
    LAML-FS iter 11: σ̂²=4.152e-02 λ = [7.011e-5]
    LAML-FS converged at iteration 11
    LAML-Newton iter 1: V=1.779717e+02 |grad|=1.278e-07
    LAML init: ρ = [-9.565]
    LAML-FS iter 1: σ̂²=4.144e-02 λ = [0.0001233]
    LAML-FS iter 2: σ̂²=4.191e-02 λ = [0.0001393]
    LAML-FS iter 3: σ̂²=4.204e-02 λ = [0.0001439]
    LAML-FS iter 4: σ̂²=4.208e-02 λ = [0.0001452]
    LAML-FS iter 5: σ̂²=4.209e-02 λ = [0.0001455]
    LAML-FS iter 10: σ̂²=4.209e-02 λ = [0.0001457]
    LAML-FS iter 12: σ̂²=4.209e-02 λ = [0.0001457]
    LAML-FS converged at iteration 12
    LAML-Newton iter 1: V=1.782108e+02 |grad|=1.622e-07
    LAML init: ρ = [-8.834]
    LAML-FS iter 1: σ̂²=4.003e-02 λ = [0.0002827]
    LAML-FS iter 2: σ̂²=4.052e-02 λ = [0.0003703]
    LAML-FS iter 3: σ̂²=4.076e-02 λ = [0.0004173]
    LAML-FS iter 4: σ̂²=4.087e-02 λ = [0.0004414]
    LAML-FS iter 5: σ̂²=4.093e-02 λ = [0.0004535]
    LAML-FS iter 10: σ̂²=4.098e-02 λ = [0.0004651]
    LAML-FS iter 20: σ̂²=4.098e-02 λ = [0.0004654]
    LAML-FS converged at iteration 20
    LAML-Newton iter 1: V=1.813249e+02 |grad|=5.037e-07
    LAML init: ρ = [-7.673]
    LAML-FS iter 1: σ̂²=4.060e-02 λ = [0.0008994]
    LAML-FS iter 2: σ̂²=4.098e-02 λ = [0.001385]
    LAML-FS iter 3: σ̂²=4.124e-02 λ = [0.001864]
    LAML-FS iter 4: σ̂²=4.144e-02 λ = [0.002291]
    LAML-FS iter 5: σ̂²=4.157e-02 λ = [0.002645]
    LAML-FS iter 10: σ̂²=4.184e-02 λ = [0.003483]
    LAML-FS iter 20: σ̂²=4.189e-02 λ = [0.003668]
    LAML-FS iter 30: σ̂²=4.189e-02 λ = [0.003673]
    LAML-Newton iter 1: V=1.823454e+02 |grad|=1.106e-05
    LAML-Newton iter 2: V=1.823454e+02 |grad|=3.908e-11
    LAML init: ρ = [-5.607]
    LAML-FS iter 1: σ̂²=3.900e-02 λ = [0.007149]
    LAML-FS iter 2: σ̂²=3.928e-02 λ = [0.009053]
    LAML-FS iter 3: σ̂²=3.940e-02 λ = [0.009678]
    LAML-FS iter 4: σ̂²=3.943e-02 λ = [0.009847]
    LAML-FS iter 5: σ̂²=3.944e-02 λ = [0.009891]
    LAML-FS iter 10: σ̂²=3.945e-02 λ = [0.009906]
    LAML-FS iter 12: σ̂²=3.945e-02 λ = [0.009906]
    LAML-FS converged at iteration 12
    LAML-Newton iter 1: V=1.861089e+02 |grad|=6.328e-08
    LAML init: ρ = [-4.615]
    LAML-FS iter 1: σ̂²=3.880e-02 λ = [0.012]
    LAML-FS iter 2: σ̂²=3.892e-02 λ = [0.0119]
    LAML-FS iter 3: σ̂²=3.892e-02 λ = [0.0119]
    LAML-FS iter 4: σ̂²=3.892e-02 λ = [0.0119]
    LAML-FS iter 5: σ̂²=3.892e-02 λ = [0.0119]
    LAML-FS iter 6: σ̂²=3.892e-02 λ = [0.0119]
    LAML-FS converged at iteration 6
    LAML-Newton iter 1: V=1.855871e+02 |grad|=3.527e-09
    LAML init: ρ = [-4.431]
    LAML-FS iter 1: σ̂²=3.890e-02 λ = [0.0111]
    LAML-FS iter 2: σ̂²=3.885e-02 λ = [0.01115]
    LAML-FS iter 3: σ̂²=3.886e-02 λ = [0.01115]
    LAML-FS iter 4: σ̂²=3.886e-02 λ = [0.01115]
    LAML-FS iter 5: σ̂²=3.886e-02 λ = [0.01115]
    LAML-FS iter 6: σ̂²=3.886e-02 λ = [0.01115]
    LAML-FS converged at iteration 6
    LAML-Newton iter 1: V=1.861074e+02 |grad|=8.761e-09
    LAML init: ρ = [-4.496]
    LAML-FS iter 1: σ̂²=3.886e-02 λ = [0.01104]
    LAML-FS iter 2: σ̂²=3.885e-02 λ = [0.01105]
    LAML-FS iter 3: σ̂²=3.885e-02 λ = [0.01105]
    LAML-FS iter 4: σ̂²=3.885e-02 λ = [0.01105]
    LAML-FS iter 5: σ̂²=3.885e-02 λ = [0.01105]
    LAML-FS converged at iteration 5
    LAML-Newton iter 1: V=1.861860e+02 |grad|=1.600e-08
    Iter 40: obj=2.33105, SS=4.588, θ=[0.011], step=accept_new
    LAML init: ρ = [-4.505]
    LAML-FS iter 1: σ̂²=3.885e-02 λ = [0.01105]
    LAML-FS iter 2: σ̂²=3.885e-02 λ = [0.01105]
    LAML-FS iter 3: σ̂²=3.885e-02 λ = [0.01105]
    LAML-FS converged at iteration 3
    LAML-Newton iter 1: V=1.861847e+02 |grad|=5.876e-08
    LAML init: ρ = [-4.505]
    LAML-FS iter 1: σ̂²=3.885e-02 λ = [0.01105]
    LAML-FS iter 2: σ̂²=3.885e-02 λ = [0.01105]
    LAML-FS converged at iteration 2
    LAML-Newton iter 1: V=1.861848e+02 |grad|=3.224e-08
    Converged at iter 42 (objective stable)

    Final: data_loss = 4.58801, penalty = 0.074097, EDF = 3.91
    Final θ: [0.01105]
    Data loss: 4.59
    EDF: 3.91

### RodeoSolver fit (with uncertainty)

``` julia
sol_rodeo = solve(prob, RodeoSolver(n_steps=200, n_deriv=3, maxiters=200, verbose=true))
println("Data loss: ", round(sol_rodeo.data_loss, digits=2))
```

    RodeoSolver: n_steps=200, n_deriv=3, method=basic, interrogate=kramer
      σ (IBM scale): [0.095, 0.0432]
      obs_var: 0.0357
      8 approximator params

    Stage 1: Nelder-Mead (derivative-free)...
    Iter     Function value    √(Σ(yᵢ-ȳ)²)/n 
    ------   --------------    --------------
         0     1.265500e+04     2.876929e+03
     * time: 0.008934974670410156
        40    -1.595182e+01     6.619516e+01
     * time: 0.21381711959838867
        80    -2.376614e+01     2.085400e+00
     * time: 0.27030301094055176
       120    -2.611731e+01     1.201718e-01
     * time: 0.3150451183319092
       160    -2.661262e+01     4.247521e-02
     * time: 0.35877394676208496
       200    -2.682353e+01     3.228791e-02
     * time: 0.3994441032409668
      NM loss: -26.863

    Stage 2: L-BFGS refinement...
    Iter     Function value   Gradient norm 
         0    -2.686256e+01     9.322596e+00
     * time: 3.409385681152344e-5
        20    -2.761372e+01     2.007695e+01
     * time: 0.37317705154418945
        40    -2.764754e+01     8.074626e-01
     * time: 0.6034021377563477
        60    -2.769551e+01     8.961737e-01
     * time: 0.8365440368652344
      Converged: true
      Final -loglik: -27.696
      FS cycle 1: λ = [10.3]
      FS cycle 2: λ = [47.3]
      FS cycle 3: λ = [153.0]
      Final λ after FS: [153.0]

    Final: data_SS=4.6339 -loglik=-25.566
    Data loss: 4.63

## Results

### Fitted trajectories

``` julia
p1 = plot(sol_ode.t, sol_ode[1,:], label="True", lw=2, color=:black, ls=:dash,
          xlabel="Time (h)", ylabel="S (g/L)", title="Substrate")
scatter!(p1, data_t, data[:, 1], label="Data", ms=3, alpha=0.5, color=:gray)
plot!(p1, data_t, sol_laml.fitted_values[:, 1], label="LAML", lw=2, color=:blue)
plot!(p1, data_t, sol_rodeo.fitted_values[:, 1], label="Rodeo", lw=2, color=:green)

p2 = plot(sol_ode.t, sol_ode[2,:], label="True", lw=2, color=:black, ls=:dash,
          xlabel="Time (h)", ylabel="X (g/L)", title="Biomass")
scatter!(p2, data_t, data[:, 2], label="Data", ms=3, alpha=0.5, color=:gray)
plot!(p2, data_t, sol_laml.fitted_values[:, 2], label="LAML", lw=2, color=:blue)
plot!(p2, data_t, sol_rodeo.fitted_values[:, 2], label="Rodeo", lw=2, color=:green)

plot(p1, p2, layout=(1, 2), size=(800, 350))
```

![](10_chemostat_files/figure-commonmark/cell-8-output-1.svg)

### Recovered growth kinetics

``` julia
S_eval = range(0.5, 10.0, length=100)
μ_true_vals = [S / (2.0 + S) for S in S_eval]
μ_laml = [sol_laml.unknown_functions[:μ](S) for S in S_eval]
μ_rodeo = [sol_rodeo.unknown_functions[:μ](S) for S in S_eval]

plot(S_eval, μ_true_vals, label="True μ(S) = S/(2+S)", lw=3, color=:black, ls=:dash,
     xlabel="Substrate S (g/L)", ylabel="Specific growth rate μ(S) (h⁻¹)",
     title="Recovered growth kinetics", legend=:bottomright)
plot!(S_eval, μ_laml, label="LAML", lw=2, color=:blue)
plot!(S_eval, μ_rodeo, label="RodeoSolver", lw=2, color=:green)
hline!([1.0], ls=:dot, color=:gray, alpha=0.5, label="μmax")
```

![](10_chemostat_files/figure-commonmark/cell-9-output-1.svg)

Both solvers recover the saturating Monod curve without assuming any
parametric form. The key features are correctly identified:

1.  **Linear increase** at low substrate concentrations (first-order
    kinetics)
2.  **Saturation** approaching $\mu_{\max}$ at high concentrations
3.  **Half-saturation** correctly located near $K_s = 2$ g/L

## Residual Diagnostics

Good model fit can be verified using the built-in residual diagnostics:

    Residual diagnostics (LAML):
      RMSE S: 0.2536
      RMSE X: 0.1044
      Durbin-Watson: [1.355, 1.646]

``` julia
acf = diag.acf
nlags = size(acf, 1) - 1
p_acf = bar(0:nlags, acf[:, 1], label="S residual ACF", alpha=0.7, color=:purple,
            xlabel="Lag", ylabel="Autocorrelation",
            title="Residual autocorrelation")
bar!(0:nlags, acf[:, 2], label="X residual ACF", alpha=0.7, color=:teal)
hline!([1.96 / sqrt(length(data_t)), -1.96 / sqrt(length(data_t))],
       ls=:dash, color=:gray, label="95% CI")
p_acf
```

![](10_chemostat_files/figure-commonmark/cell-11-output-1.svg)

## Substrate Inhibition: What If Monod Is Wrong?

In many industrial fermentations, high substrate concentrations actually
**inhibit** growth. Let’s see what happens when the true kinetics
include inhibition:

``` julia
# Haldane kinetics: μ(S) = μmax*S / (Ks + S + S²/Ki)
function chemo_haldane!(du, u, p, t)
    S, X = u
    μ = 1.0 * S / (2.0 + S + S^2 / 15.0)  # Ki = 15
    du[1] = 0.3 * (10.0 - S) - μ * X / 0.5
    du[2] = μ * X - 0.3 * X
end

Random.seed!(123)
sol_haldane = OrdinaryDiffEq.solve(ODEProblem(chemo_haldane!, u0, tspan), Tsit5(), saveat=0.5)
data_haldane = max.(hcat(sol_haldane[1,:], sol_haldane[2,:]) .+
                    hcat(0.3 .* randn(length(sol_haldane.t)), 0.1 .* randn(length(sol_haldane.t))), 0.01)

prob_h = PSMProblem(chemostat!, u0, tspan,
    [BSplineApproximator(:μ, (0.0, 12.0), 10; initial=S -> 0.3*S/(2.0+S))];
    data_times=sol_haldane.t, data_values=data_haldane,
    obs_to_state=[1, 2], known_params=(D=0.3, Sin=10.0, Y=0.5), solver=Tsit5())

sol_h = solve(prob_h, LAML(maxiters=200, verbose=false))

S_eval_h = range(0.5, 10.0, length=100)
μ_haldane = [S / (2.0 + S + S^2 / 15.0) for S in S_eval_h]
μ_est_h = [sol_h.unknown_functions[:μ](S) for S in S_eval_h]

plot(S_eval_h, μ_haldane, label="True (Haldane)", lw=3, color=:black, ls=:dash,
     xlabel="Substrate S (g/L)", ylabel="μ(S) (h⁻¹)",
     title="Detecting substrate inhibition", legend=:topright)
plot!(S_eval_h, μ_est_h, label="PSM estimate", lw=2, color=:red)
```

![](10_chemostat_files/figure-commonmark/cell-12-output-1.svg)

The PSM successfully detects the **non-monotonic** growth kinetics — the
specific growth rate increases, peaks, and then declines — without any
assumption about inhibition.

## Diagnostic Plots

A standard 4-panel diagnostic display assesses residual behaviour. The
QQ plot checks normality of standardized residuals, “Residuals vs
Fitted” detects systematic patterns, the histogram visualises the
residual distribution, and “Observed vs Fitted” checks overall
calibration.

``` julia
diag = psm_appraise(sol_laml)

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

![](10_chemostat_files/figure-commonmark/cell-13-output-1.svg)

    Durbin-Watson: 1.355, 1.646

## Key Takeaways

1.  **Chemostat dynamics** are a natural fit for PSMs — the growth
    kinetics are the main unknown
2.  **Both LAML and RodeoSolver** accurately recover Monod kinetics from
    noisy time series
3.  **Non-standard kinetics** (e.g., substrate inhibition) are detected
    automatically
4.  **Residual diagnostics** help verify model adequacy and detect
    systematic departures
