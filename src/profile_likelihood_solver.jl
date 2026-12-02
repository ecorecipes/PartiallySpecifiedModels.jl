# ─── Profile likelihood solver ─────────────────────────────────────
#
# For identifiability analysis and confidence interval construction.
# For each parameter βⱼ, sweeps it over a grid while optimising all
# other parameters at each grid point.  Returns likelihood-ratio CIs.
#
# Reference: Simpson & Maclaren (2023), PLOS Comp Biol
#            Raue et al. (2009), Bioinformatics

using LinearAlgebra: dot, norm

"""
    _normal_quantile(p) → Float64

Standard-normal inverse CDF Φ⁻¹(p) via Acklam's rational approximation
(relative error < 1.15e-9). Self-contained — avoids a Distributions
dependency for computing χ² thresholds.
"""
function _normal_quantile(p::Float64)
    (p <= 0.0) && return -Inf
    (p >= 1.0) && return Inf
    a = (
        -3.969683028665376e+1, 2.209460984245205e+2, -2.759285104469687e+2,
        1.38357751867269e+2, -3.066479806614716e+1, 2.506628277459239e+0,
    )
    b = (
        -5.447609879822406e+1, 1.615858368580409e+2, -1.556989798598866e+2,
        6.680131188771972e+1, -1.328068155288572e+1,
    )
    c = (
        -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838e+0,
        -2.549732539343734e+0, 4.374664141464968e+0, 2.938163982698783e+0,
    )
    d = (
        7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996e+0,
        3.754408661907416e+0,
    )
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow
        q = sqrt(-2 * log(p))
        return (((((c[1] * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) * q + c[6]) /
            ((((d[1] * q + d[2]) * q + d[3]) * q + d[4]) * q + 1)
    elseif p <= phigh
        q = p - 0.5; r = q * q
        return (((((a[1] * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * r + a[6]) * q /
            (((((b[1] * r + b[2]) * r + b[3]) * r + b[4]) * r + b[5]) * r + 1)
    else
        q = sqrt(-2 * log(1 - p))
        return -(((((c[1] * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) * q + c[6]) /
            ((((d[1] * q + d[2]) * q + d[3]) * q + d[4]) * q + 1)
    end
end

"""
    _chisq1_quantile(level) → Float64

Quantile of the χ²₁ distribution at probability `level`, used as the
likelihood-ratio threshold for a pointwise profile confidence interval.
Uses the identity χ²₁ = Z²: q = Φ⁻¹((1+level)/2)².
"""
_chisq1_quantile(level::Float64) = _normal_quantile((1 + level) / 2)^2

"""
    solve(prob::PSMProblem, alg::ProfileLikelihoodSolver)

Compute profile likelihoods for unknown-function parameters.

For each profiled parameter index j, sweeps βⱼ over a grid centred on
the best-fit value while re-optimising β₋ⱼ at each grid point.  The
profile likelihood curve is used to compute likelihood-ratio confidence
intervals at the specified level.

First runs a full LAML fit to obtain the MLE, then profiles each
requested parameter.

# Returns
`PSMSolution` where `convergence` contains `:profiles` (a Dict mapping
parameter index → NamedTuple of grid values, profile likelihoods, and CI).
"""
function SciMLBase.solve(prob::PSMProblem, alg::ProfileLikelihoodSolver)
    _validate_problem(prob, "ProfileLikelihoodSolver")
    # The profile statistic ΔPenSS/σ̂² is the fixed-smoothing Gaussian
    # likelihood ratio; its χ²₁ calibration does not hold for other
    # families, so refuse rather than return wrong CIs.
    prob.likelihood isa GaussianLikelihood ||
        error(
        "ProfileLikelihoodSolver supports Gaussian likelihoods only " *
            "(the penalized-SS profile statistic is χ²₁-calibrated for " *
            "Gaussian errors); got $(typeof(prob.likelihood))."
    )
    verbose = alg.verbose

    # ── Step 1: Full LAML fit for MLE ────────────────────────────
    if verbose
        println("ProfileLikelihoodSolver: Running initial LAML fit...")
    end
    base_sol = SciMLBase.solve(prob, alg.base_alg)
    beta_mle = Float64.(collect(base_sol.parameters))
    n_beta = length(beta_mle)
    mle_obj = base_sol.objective

    if verbose
        println("  MLE objective = $(round(mle_obj, sigdigits = 6)), $n_beta parameters")
    end

    # Determine which parameters to profile
    raw_indices = alg.param_indices === nothing ? collect(1:n_beta) : alg.param_indices
    indices = Int[i for i in raw_indices if 1 <= i <= n_beta]

    if verbose
        println("  Profiling $(length(indices)) parameters...")
    end

    # ── Step 2: Profile each parameter ───────────────────────────
    # Likelihood-ratio threshold = χ²₁ quantile at the requested level
    # (correct for any 0 < ci_level < 1, not just the three tabulated ones).
    chi2_threshold = _chisq1_quantile(alg.ci_level)

    # Effective number of scalar observations: only weight-carrying finite
    # cells enter both the objective and the σ̂² denominator.
    n_obs = n_usable(prob)

    profiles = Dict{Int, NamedTuple}()

    # Fitted smoothing parameters and scale from the base LAML fit. The
    # profile is taken through the PENALIZED objective at fixed λ̂: a
    # penalized spline is not identified through its raw RSS (re-optimizing
    # the nuisance coefficients without the penalty can beat the MLE's own
    # RSS, giving negative "PLR"s and nonsense CIs), so the meaningful
    # profile statistic is ΔPenSS/σ̂² ~ χ²₁, conditional on λ̂ — the
    # profile analogue of fixed-smoothing (Bayesian) intervals.
    lam_hat = collect(base_sol.smoothing_params)
    sigma2_hat = max(base_sol.data_loss / max(n_obs - base_sol.edf, 1.0), 1.0e-12)

    # ── Helper: penalized objective for full beta vector ─────────
    # Route the trajectory through `simulate`, which already handles the
    # ODE, DDE, and discrete-map cases consistently with the LAML fit
    # (the previous hand-rolled version ignored prob.delays — turning DDE
    # profiles into constant 1e10 objectives and full-width CIs — and
    # iterated discrete maps once per observation instead of per step).
    S_list_prof, offs_prof, nks_prof = build_penalty_matrices(prob)
    function _profile_objective(prob, β_full; with_penalty::Bool = true)
        total_loss = 0.0
        try
            pred = simulate_psm(prob, β_full)
            for i in 1:length(prob.data_times)
                for j in 1:size(prob.data_values, 2)
                    w = prob.data_weights[i, j]
                    y = prob.data_values[i, j]
                    _usable(y, w) || continue
                    total_loss += w * (y - pred[i, j])^2
                end
            end
        catch e
            _is_program_error(e) && rethrow()
            return Inf
        end
        # Penalty at the FITTED smoothing parameters λ̂, over exactly the
        # penalty BLOCKS LAML used: `base_sol.smoothing_params` carries one
        # λ̂ per entry of `build_penalty_matrices` (unpenalized
        # approximators — e.g. NeuralApproximator with penalty_weight=0 —
        # contribute none; a multi-block `penalty_blocks` type contributes
        # one per block), so lam_hat aligns index-for-index with
        # S_list_prof here. Indexing by raw approximator position instead
        # mis-assigned λ̂ for mixed sets.
        if with_penalty
            for k in eachindex(S_list_prof)
                off = offs_prof[k]
                nk = nks_prof[k]
                pk = β_full[(off + 1):(off + nk)]
                lam_l = k <= length(lam_hat) ? lam_hat[k] : 1.0
                total_loss += lam_l * dot(pk, S_list_prof[k] * pk)
            end
        end
        return total_loss
    end

    # ── Estimate per-parameter scale via finite-difference Hessian diagonal ──
    mle_obj_val = _profile_objective(prob, beta_mle)
    hess_diag = zeros(n_beta)
    for j in 1:n_beta
        h = max(abs(beta_mle[j]) * 1.0e-4, 1.0e-5)
        bp = copy(beta_mle); bp[j] += h
        bm = copy(beta_mle); bm[j] -= h
        fp = _profile_objective(prob, bp)
        fm = _profile_objective(prob, bm)
        hess_diag[j] = (fp - 2 * mle_obj_val + fm) / h^2
    end

    if verbose
        println("  Hessian diagonal: ", [round(h, sigdigits = 3) for h in hess_diag])
    end

    function _profile_one_param(idx::Int)
        if verbose
            println("  Profiling parameter $idx (MLE=$(round(beta_mle[idx], sigdigits = 4)))...")
        end

        if isfinite(hess_diag[idx]) && hess_diag[idx] > 1.0e-8
            sigma_j = sqrt(2.0 * max(sigma2_hat, 1.0e-12) / hess_diag[idx])
        else
            sigma_j = max(abs(beta_mle[idx]) * 0.3, 0.1)
        end
        half_width = 4.0 * sigma_j
        grid = collect(
            range(
                beta_mle[idx] - half_width, beta_mle[idx] + half_width,
                length = alg.n_profile_points
            )
        )
        if !any(g -> isapprox(g, beta_mle[idx]; atol = 1.0e-12), grid)
            grid = sort(vcat(grid, beta_mle[idx]))
        end
        n_grid = length(grid)

        profile_obj = fill(Inf, n_grid)
        profile_beta = Vector{Vector{Float64}}(undef, n_grid)
        other_idx = [i for i in 1:n_beta if i != idx]
        mle_gi = argmin(abs.(grid .- beta_mle[idx]))

        function make_profile_loss(beta_template, other_idx_list)
            function profile_loss(β_other_eval)
                β_full = copy(beta_template)
                for (oi, ov) in enumerate(other_idx_list)
                    β_full[ov] = β_other_eval[oi]
                end
                return _profile_objective(prob, β_full)
            end
            return profile_loss
        end

        function _eval_grid_point!(gi, gval, beta_warm)
            beta_fixed = copy(beta_warm)
            beta_fixed[idx] = gval
            beta_other = beta_fixed[other_idx]

            if length(beta_other) > 0
                ploss = make_profile_loss(beta_fixed, other_idx)
                opt_result = Optim.optimize(
                    ploss, beta_other,
                    Optim.NelderMead(),
                    Optim.Options(
                        iterations = 5000,
                        f_abstol = 1.0e-10,
                        show_trace = false
                    )
                )
                beta_other_opt = Optim.minimizer(opt_result)
                profile_obj[gi] = Optim.minimum(opt_result)

                β_full = copy(beta_fixed)
                for (oi, ov) in enumerate(other_idx)
                    β_full[ov] = beta_other_opt[oi]
                end
                profile_beta[gi] = β_full
                return β_full
            else
                profile_obj[gi] = _profile_objective(prob, beta_fixed)
                profile_beta[gi] = copy(beta_fixed)
                return beta_fixed
            end
        end

        beta_warm_r = _eval_grid_point!(mle_gi, grid[mle_gi], beta_mle)
        beta_warm_right = copy(beta_warm_r)
        for gi in (mle_gi + 1):n_grid
            beta_warm_right = _eval_grid_point!(gi, grid[gi], beta_warm_right)
        end
        beta_warm_left = copy(beta_warm_r)
        for gi in (mle_gi - 1):-1:1
            beta_warm_left = _eval_grid_point!(gi, grid[gi], beta_warm_left)
        end

        pen_at_mle = _profile_objective(prob, beta_mle; with_penalty = true)
        if isfinite(pen_at_mle)
            profile_obj[mle_gi] = min(profile_obj[mle_gi], pen_at_mle)
        end
        finite_objs = filter(isfinite, profile_obj)
        pen_min = isempty(finite_objs) ? Inf : minimum(finite_objs)
        plr = [
            isfinite(o) && isfinite(pen_min) ? (o - pen_min) / max(sigma2_hat, 1.0e-30) : Inf
                for o in profile_obj
        ]

        _cross(gL, gR, pL, pR) =
            (isfinite(pL) && isfinite(pR) && pR != pL) ?
            gL + (chi2_threshold - pL) / (pR - pL) * (gR - gL) : gR

        in_ci = plr .< chi2_threshold
        i1 = findfirst(in_ci)
        i2 = findlast(in_ci)
        if i1 === nothing || i2 === nothing
            open_left = true; open_right = true
            ci_lo = grid[1]; ci_hi = grid[end]
        else
            open_left = in_ci[1]; open_right = in_ci[end]
            ci_lo = (open_left || i1 <= 1) ? grid[1] :
                _cross(grid[i1 - 1], grid[i1], plr[i1 - 1], plr[i1])
            ci_hi = (open_right || i2 >= n_grid) ? grid[end] :
                _cross(grid[i2 + 1], grid[i2], plr[i2 + 1], plr[i2])
        end

        if verbose
            lo_br = open_left ? "(" : "["
            hi_br = open_right ? ")" : "]"
            println(
                "    CI: $(lo_br)$(round(ci_lo, sigdigits = 4)), " *
                    "$(round(ci_hi, sigdigits = 4))$(hi_br)" *
                    (
                    open_left || open_right ?
                        "  (open endpoint: profile did not cross threshold)" : ""
                )
            )
        end
        return (
            grid = grid, objective = profile_obj, plr = plr,
            ci = (ci_lo, ci_hi), threshold = chi2_threshold,
            open_left = open_left, open_right = open_right,
        )
    end

    prof_results = Vector{NamedTuple}(undef, length(indices))
    if alg.parallel && Threads.nthreads() > 1
        Threads.@threads for k in eachindex(indices)
            prof_results[k] = _profile_one_param(indices[k])
        end
    else
        for k in eachindex(indices)
            prof_results[k] = _profile_one_param(indices[k])
        end
    end
    for (k, idx) in enumerate(indices)
        profiles[idx] = prof_results[k]
    end

    # Return solution with profiles in convergence field. The profiles are
    # taken at the base LAML fit, so this solution is only as converged as
    # that fit: propagate its honest convergence keys instead of hard-coding
    # converged=true (a non-converged base fit was previously reported as a
    # converged profile-likelihood solution). The base NamedTuple also
    # carries V_beta/sigma2, which downstream CI code expects.
    base_conv = base_sol.convergence
    base_keys = base_conv isa NamedTuple ? base_conv :
        (converged = false, reason = :unknown_base_convergence)
    return PSMSolution(
        base_sol.parameters, base_sol.objective, base_sol.data_loss,
        base_sol.edf, base_sol.smoothing_params,
        base_sol.fitted_values, base_sol.data_values,
        base_sol.data_times, base_sol.unknown_functions,
        merge(
            base_keys,
            (
                method = :profile_likelihood,
                profiles = profiles, mle_objective = mle_obj,
            )
        )
    )
end
