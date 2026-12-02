# ─── EcologicalInterfaces.jl & DecisionAnalysis.jl adapter ─────────
#
# Defines `ManagedPSM`, `sample_belief`, and `EcologicalInterfaces` verbs
# (`with_parameters`, `apply_action`, `simulate`, `outcome`, `parameter_draws`,
# `draw_weights`) so fitted PSMs work directly with `EcologicalInterfaces` alone
# AND plug seamlessly into `DecisionAnalysis.jl` (`outcomes`, `payoff_table`,
# `decide`, `evpi`, `evppi`, `evsi`, `SampleBelief`) when `using DecisionAnalysis`
# is loaded.

"""
    ManagedPSM(prob::PSMProblem, action_fn, outcome_fn; beta=nothing)

Wraps a [`PSMProblem`](@ref) together with:
- `action_fn(prob, action) -> PSMProblem`: applies a management action to the
  model (e.g. modifying `known_params`, `u0`, or `dynamics!`), and
- `outcome_fn(traj, prob, action) -> NamedTuple` (or `Real`): extracts scalar
  management outcomes from the simulated trajectory `traj = simulate_psm(prob, beta)`.

Implements the `EcologicalInterfaces` adapter verbs (`with_parameters`,
`apply_action`, `simulate`, `outcome`) directly, so `DecisionAnalysis.outcomes(managed, actions, belief)`
and standalone `EcologicalInterfaces` workflows both work seamlessly.
"""
struct ManagedPSM{P <: PSMProblem, A, O}
    prob::P
    action_fn::A
    outcome_fn::O
    beta::Union{Nothing, Vector{Float64}}
    action::Any
end

function ManagedPSM(
        prob::PSMProblem, action_fn, outcome_fn;
        beta::Union{Nothing, AbstractVector} = nothing,
        action = nothing
    )
    b = beta === nothing ? nothing : Vector{Float64}(beta)
    return ManagedPSM{typeof(prob), typeof(action_fn), typeof(outcome_fn)}(
        prob, action_fn, outcome_fn, b, action
    )
end

function _coef_column_names(prob::PSMProblem)
    return Symbol[Symbol("$(a.name)_$i") for a in prob.approximators for i in 1:nparams(a)]
end

function _draws_to_columntable(
        draws::Vector{Vector{Float64}}, prob::PSMProblem;
        summary_fn = nothing
    )
    n = length(draws)
    n >= 1 || throw(ArgumentError("sample_belief: need at least one parameter draw"))
    cnames = _coef_column_names(prob)
    np = length(cnames)
    pairs_vec = Pair{Symbol, Any}[:beta => draws]
    for j in 1:np
        push!(pairs_vec, cnames[j] => Float64[draws[i][j] for i in 1:n])
    end
    if summary_fn !== nothing
        first_s = summary_fn(draws[1], prob)
        first_s isa NamedTuple || throw(
            ArgumentError(
                "sample_belief: summary_fn(beta, prob) must return a NamedTuple, got $(typeof(first_s))"
            )
        )
        skeys = keys(first_s)
        svals = [Vector{Float64}(undef, n) for _ in skeys]
        for (k, v) in enumerate(values(first_s))
            svals[k][1] = Float64(v)
        end
        for i in 2:n
            si = summary_fn(draws[i], prob)
            for (k, v) in enumerate(values(si))
                svals[k][i] = Float64(v)
            end
        end
        for (k, sk) in enumerate(skeys)
            push!(pairs_vec, sk => svals[k])
        end
    end
    return NamedTuple(pairs_vec)
end

# ─── EcologicalInterfaces adapter verbs ─────────────────────────────

function EcologicalInterfaces.with_parameters(m::ManagedPSM, θ::NamedTuple)
    beta = if haskey(θ, :beta)
        Vector{Float64}(θ.beta)
    else
        cnames = _coef_column_names(m.prob)
        Float64[Float64(getproperty(θ, cn)) for cn in cnames]
    end
    return ManagedPSM(m.prob, m.action_fn, m.outcome_fn; beta = beta, action = m.action)
end

function EcologicalInterfaces.apply_action(
        m::ManagedPSM,
        ::EcologicalInterfaces.NoIntervention
    )
    return ManagedPSM(
        m.prob, m.action_fn, m.outcome_fn;
        beta = m.beta, action = EcologicalInterfaces.no_intervention
    )
end

function EcologicalInterfaces.apply_action(m::ManagedPSM, action)
    prob_acted = m.action_fn(m.prob, action)
    return ManagedPSM(prob_acted, m.action_fn, m.outcome_fn; beta = m.beta, action = action)
end

function EcologicalInterfaces.simulate(
        m::ManagedPSM;
        rng::AbstractRNG = Random.default_rng()
    )
    m.beta === nothing && throw(
        ArgumentError(
            "EcologicalInterfaces.simulate(::ManagedPSM): parameters not bound yet; call with_parameters first."
        )
    )
    return simulate_psm(m.prob, m.beta)
end

function EcologicalInterfaces.outcome(m::ManagedPSM, traj)
    return m.outcome_fn(traj, m.prob, m.action)
end

# EcologicalInterfaces.parameter_draws / draw_weights adapters on BootstrapResult
function EcologicalInterfaces.parameter_draws(bs::BootstrapResult)
    nc = size(bs.coefs, 2)
    return NamedTuple{Tuple(Symbol("c$j") for j in 1:nc)}(
        Tuple(Vector{Float64}(bs.coefs[:, j]) for j in 1:nc)
    )
end

function EcologicalInterfaces.draw_weights(bs::BootstrapResult)
    n = size(bs.coefs, 1)
    n == 0 && return Float64[]
    return fill(1.0 / n, n)
end

# Hook implemented by PartiallySpecifiedModelsDecisionAnalysisExt
function _psm_sample_belief(source, prob; kwargs...)
    throw(
        ArgumentError(
            "sample_belief requires DecisionAnalysis.jl to be loaded (`using DecisionAnalysis`)."
        )
    )
end

"""
    sample_belief(sol::PSMSolution, prob::PSMProblem; n=500, thin=1,
                  unconditional=false, rng=Random.default_rng(),
                  summary_fn=nothing)
    sample_belief(bs::BootstrapResult, prob::PSMProblem; summary_fn=nothing)

Convert parameter uncertainty from a fitted PSM (`PSMSolution` or
`BootstrapResult`) into a `DecisionAnalysis.SampleBelief` (requires
`using DecisionAnalysis`).

Each draw stores the full parameter vector under `:beta` (plus each
approximator's named coefficients `Symbol("\$(name)_\$i")` or any custom
interpretable summaries returned as a `NamedTuple` by `summary_fn(beta, prob)`),
allowing direct EVPPI computation over interpretable ecological quantities.
"""
sample_belief(sol::PSMSolution, prob::PSMProblem; kwargs...) =
    _psm_sample_belief(sol, prob; kwargs...)
sample_belief(bs::BootstrapResult, prob::PSMProblem; kwargs...) =
    _psm_sample_belief(bs, prob; kwargs...)
