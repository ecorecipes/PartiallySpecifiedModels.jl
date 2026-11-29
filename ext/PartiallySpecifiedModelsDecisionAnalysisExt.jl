module PartiallySpecifiedModelsDecisionAnalysisExt

using PartiallySpecifiedModels
const PSM = PartiallySpecifiedModels
using DecisionAnalysis
using EcologicalInterfaces
using Random

function PSM._psm_sample_belief(sol::PSM.PSMSolution, prob::PSM.PSMProblem;
                                n::Integer=500, thin::Integer=1,
                                unconditional::Bool=false,
                                rng::AbstractRNG=Random.default_rng(),
                                summary_fn=nothing)
    draws = PSM.posterior_draws(sol, prob; n=n, thin=thin,
                                unconditional=unconditional, rng=rng)
    cols = PSM._draws_to_columntable(draws, prob; summary_fn=summary_fn)
    DecisionAnalysis.SampleBelief(cols)
end

function PSM._psm_sample_belief(bs::PSM.BootstrapResult, prob::PSM.PSMProblem;
                                summary_fn=nothing)
    draws = PSM.posterior_draws(bs)
    cols = PSM._draws_to_columntable(draws, prob; summary_fn=summary_fn)
    DecisionAnalysis.SampleBelief(cols)
end

# Forward DecisionAnalysis adapter verbs to EcologicalInterfaces when running against
# a DecisionAnalysis version that has not yet re-exported EcologicalInterfaces verbs.
# Once DecisionAnalysis.with_parameters === EcologicalInterfaces.with_parameters, the
# methods defined in `src/decision_interface.jl` apply directly with zero overwrites.
if DecisionAnalysis.with_parameters !== EcologicalInterfaces.with_parameters
    DecisionAnalysis.with_parameters(m::PSM.ManagedPSM, θ::NamedTuple) =
        EcologicalInterfaces.with_parameters(m, θ)
end
if DecisionAnalysis.apply_action !== EcologicalInterfaces.apply_action
    DecisionAnalysis.apply_action(m::PSM.ManagedPSM, action) =
        EcologicalInterfaces.apply_action(m, action)
end
if DecisionAnalysis.simulate !== EcologicalInterfaces.simulate
    DecisionAnalysis.simulate(m::PSM.ManagedPSM; rng::AbstractRNG=Random.default_rng()) =
        EcologicalInterfaces.simulate(m; rng=rng)
end
if DecisionAnalysis.outcome !== EcologicalInterfaces.outcome
    DecisionAnalysis.outcome(m::PSM.ManagedPSM, traj) =
        EcologicalInterfaces.outcome(m, traj)
end
if DecisionAnalysis.parameter_draws !== EcologicalInterfaces.parameter_draws
    DecisionAnalysis.parameter_draws(bs::PSM.BootstrapResult) =
        EcologicalInterfaces.parameter_draws(bs)
end
if DecisionAnalysis.draw_weights !== EcologicalInterfaces.draw_weights
    DecisionAnalysis.draw_weights(bs::PSM.BootstrapResult) =
        EcologicalInterfaces.draw_weights(bs)
end

end # module
