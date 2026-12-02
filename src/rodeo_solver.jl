# ─── Rodeo Solver for PSMProblem ─────────────────────────────────────
#
# Uses the probabilistic ODE solver (rodeo) for parameter inference
# in partially specified models. The key idea:
#
# 1. The probabilistic solver approximates the ODE solution AND provides
#    uncertainty estimates via Kalman filtering/smoothing
# 2. The approximate loglikelihood p(Y|β) is differentiable w.r.t.
#    unknown function parameters β
# 3. L-BFGS optimizes β to maximize the loglikelihood
#
# Supports both "basic" (plug-in mean) and "fenrir" (marginal) likelihood
# approximations.
#
# Reference: Wu & Lysy (2024), Tronarp et al (2022)

"""
    solve(prob::PSMProblem, alg::RodeoSolver)

Fit a partially specified model using the RODEO probabilistic-numerics
solver (named after Wu & Lysy's `rodeo` package, the algorithmic
reference for this implementation). An integrated Brownian motion
(IBM) prior is placed over the state and Kalman filtering/smoothing is
used to condition on both the observations and the ODE constraints.

# Algorithm
1. Discretise the time span on a fine grid (`n_steps` points).
2. Set up the IBM prior of order `n_deriv` for each state variable.
3. Forward Kalman filter: propagate the IBM prior and assimilate data
   observations and ODE residual pseudo-observations.
4. Rauch–Tung–Striebel backward smoother to obtain the posterior state.
5. Optimise unknown-function parameters by maximising the marginal
   log-likelihood of the Kalman filter.

# References
- Tronarp et al. (2022), "Fenrir: Physics-Enhanced Regression for Initial
  Value Problems", ICML.

# Returns
`PSMSolution` with fitted parameters, trajectory, and unknown functions.

# Masked data

This solver does NOT support masked observations and raises an error if
any data cell is masked (`data_weights == 0` or a non-finite
`data_values` entry). Its likelihood is evaluated inside a Kalman /
particle recursion with no per-cell mask: honouring a mask means skipping
the FILTER UPDATE, not merely the density term, for the masked cells.
Left unguarded the masked cells corrupt the filter state while the run
still looks like an ordinary converged fit, so it fails loudly instead.
Drop the masked rows from `data_times`/`data_values`, or use one of the
masking-capable solvers (`LAML`, `GCVSolver`, `CollocationLAML`,
`GradientMatching`, `TwoStageSolver`, `BNGSolver`, `ODINSolver`,
`RKHSSolver`, `IntegralMatchingSolver`, `AdamSolver`,
`MultipleShootingSolver`, `DerivativeFreeSolver`, `MCMCSolver`,
`MagiSolver`, `VariationalSolver`, `ABCSolver`,
`ProfileLikelihoodSolver`).
"""
function SciMLBase.solve(prob::PSMProblem, alg::RodeoSolver)
    _validate_problem(
        prob, "RodeoSolver"; require_continuous = true,
        reject_delays = true, delay_reason =
            "It builds a probabilistic ODE / GP state-space manifold from the 4-argument ODE signature f!(du, u, p, t)."
    )
    _require_gaussian_likelihood(prob, "RodeoSolver")
    _reject_masked_data(prob, "RodeoSolver")
    verbose = alg.verbose
    u0_init = _resolve_u0_init(prob)
    n_vars = length(u0_init)
    n_obs = size(prob.data_values, 2)
    n_t = length(prob.data_times)

    if verbose
        println(
            "RodeoSolver: n_steps=$(alg.n_steps), n_deriv=$(alg.n_deriv), " *
                "method=$(alg.method), interrogate=$(alg.interrogate)"
        )
    end

    # Initialize parameters
    beta = Float64[]
    for approx in prob.approximators
        append!(beta, initial_params(approx))
    end
    n_beta = length(beta)

    # Sigma parameters (IBM scale): one per state variable
    # Auto-scale from data range
    sigma = if alg.sigma === nothing
        sig = Float64[]
        for k in 1:n_vars
            # Check if this state is observed
            obs_idx = findfirst(j -> prob.obs_to_state[j] == k, 1:n_obs)
            if obs_idx !== nothing
                data_range = maximum(prob.data_values[:, obs_idx]) -
                    minimum(prob.data_values[:, obs_idx])
                push!(sig, max(data_range * 0.01, 0.01))
            else
                push!(sig, 1.0)
            end
        end
        sig
    else
        alg.sigma
    end

    # Observation noise variance (auto-estimate from data if not provided)
    obs_var = if alg.obs_var === nothing
        # Rough estimate: 1% of data variance
        total_var = 0.0
        for j in 1:n_obs
            total_var += var(prob.data_values[:, j])
        end
        max(total_var / n_obs * 0.01, 1.0e-4)
    else
        alg.obs_var
    end

    if verbose
        println("  σ (IBM scale): $(round.(sigma, sigdigits = 3))")
        println("  obs_var: $(round(obs_var, sigdigits = 3))")
        println("  $(n_beta) approximator params")
    end

    # Choose loglikelihood method
    loglik_fn = alg.method == :fenrir ? fenrir_loglik : basic_loglik

    # Compute smoothing penalty matrices for B-spline approximators
    smooth_mats = Matrix{Float64}[]
    smooth_offsets = Int[]
    offset_acc = 0
    for approx in prob.approximators
        np = nparams(approx)
        if approx isa BSplineApproximator
            knots_x = collect(
                range(
                    approx.domain[1], approx.domain[2],
                    length = approx.nknots
                )
            )
            S = spline_penalty_matrix(knots_x)
            push!(smooth_mats, S)
            push!(smooth_offsets, offset_acc)
        elseif approx isa TensorBSplineApproximator
            push!(smooth_mats, penalty_matrix(approx))
            push!(smooth_offsets, offset_acc)
        elseif approx isa SingleIndexApproximator
            push!(smooth_mats, penalty_matrix(approx))
            push!(smooth_offsets, offset_acc)
        elseif approx isa TransformedCovariateApproximator
            push!(smooth_mats, penalty_matrix(approx))
            push!(smooth_offsets, offset_acc)
        elseif approx isa SPDEApproximator
            S = penalty_matrix(approx)
            if S !== nothing
                push!(smooth_mats, S)
                push!(smooth_offsets, offset_acc)
            end
        elseif approx isa ShapeConstrainedSPDEApproximator
            S = penalty_matrix(approx)
            if S !== nothing
                push!(smooth_mats, S)
                push!(smooth_offsets, offset_acc)
            end
        elseif approx isa ShapeConstrainedGPApproximator
            S = penalty_matrix(approx)
            if S !== nothing
                push!(smooth_mats, S)
                push!(smooth_offsets, offset_acc)
            end
        elseif !(approx isa _BUILTIN_APPROX_TYPES)
            # Custom protocol types: generic penalty (built-in treatment
            # above unchanged; see _BUILTIN_APPROX_TYPES).
            S = penalty_matrix(approx)
            if S !== nothing
                push!(smooth_mats, S)
                push!(smooth_offsets, offset_acc)
            end
        end
        offset_acc += np
    end

    # Initialize per-term smoothing parameters (dimensionless on log-likelihood scale)
    n_smooth = length(smooth_mats)
    edf_total = NaN
    smooth_lambdas = fill(0.1, n_smooth)

    # Optimization: maximize loglikelihood w.r.t. beta
    function neg_loglik(β_)
        p_ = build_autodiff_param_struct(prob, β_)
        u0_cur = Float64.(_resolve_u0(prob, p_))

        function ode_rhs!(du, u, p_unused, t)
            return prob.dynamics!(du, u, p_, t)
        end

        try
            ll = loglik_fn(
                ode_rhs!, nothing, u0_cur, prob.tspan,
                alg.n_steps, alg.n_deriv, sigma,
                Float64.(prob.data_values), Float64.(prob.data_times),
                prob.obs_to_state, obs_var;
                interrogate = alg.interrogate,
                sqrt_filter = alg.sqrt_filter
            )

            # Add smoothing penalty for B-splines
            penalty = 0.0
            for (k, (S, off)) in enumerate(zip(smooth_mats, smooth_offsets))
                np = size(S, 1)
                β_k = β_[(off + 1):(off + np)]
                penalty += smooth_lambdas[k] * dot(β_k, S * β_k)
            end

            return -ll + penalty
        catch e
            _is_program_error(e) && rethrow()
            return 1.0e10
        end
    end

    if verbose
        println("\nStage 1: Nelder-Mead (derivative-free)...")
    end

    # Stage 1: Nelder-Mead for robust initial exploration
    result_nm = Optim.optimize(
        neg_loglik,
        beta,
        Optim.NelderMead(),
        Optim.Options(
            iterations = alg.maxiters,
            show_trace = verbose,
            show_every = max(1, alg.maxiters ÷ 5),
            f_reltol = 1.0e-8,
        )
    )
    beta_nm = Optim.minimizer(result_nm)

    if verbose
        println("  NM loss: $(round(Optim.minimum(result_nm), sigdigits = 5))")
        println("\nStage 2: L-BFGS refinement...")
    end

    # Stage 2: L-BFGS refinement from NM solution
    # Use central finite differences for gradient
    function fd_gradient(β_)
        g = zeros(length(β_))
        ε = 1.0e-5
        for i in eachindex(β_)
            β_p = copy(β_); β_p[i] += ε
            β_m = copy(β_); β_m[i] -= ε
            fp = neg_loglik(β_p)
            fm = neg_loglik(β_m)
            if isfinite(fp) && isfinite(fm)
                g[i] = (fp - fm) / (2ε)
            else
                g[i] = 0.0
            end
        end
        gnorm = norm(g)
        if gnorm > 1.0e6
            g .*= 1.0e6 / gnorm
        end
        return g
    end

    result = Optim.optimize(
        neg_loglik,
        fd_gradient,
        beta_nm,
        Optim.LBFGS(linesearch = LineSearches.BackTracking()),
        Optim.Options(
            iterations = alg.maxiters,
            show_trace = verbose,
            show_every = max(1, alg.maxiters ÷ 10),
            g_tol = 1.0e-6,
            f_reltol = 1.0e-10,
        );
        inplace = false
    )
    beta_opt = Optim.minimizer(result)
    final_neg_loglik = Optim.minimum(result)

    if verbose
        println("  Converged: $(Optim.converged(result))")
        println("  Final -loglik: $(round(Optim.minimum(result), sigdigits = 5))")
    end

    # ── Fellner-Schall λ refinement ──────────────────────────────
    # After optimizing β with heuristic λ, estimate λ properly via
    # the Fellner-Schall update from the LAML machinery, then re-optimize.
    # This alternating approach typically converges in 2-3 outer cycles.
    if n_smooth > 0
        for fs_cycle in 1:3
            # Compute Jacobian of predictions w.r.t. β via ForwardDiff
            function pred_vec(β_)
                p_ = build_autodiff_param_struct(prob, β_)
                u0_ = prob.u0 isa Function ? prob.u0(p_) : prob.u0
                ode_fn = ODEFunction{true, SciMLBase.FullSpecialize}(
                    (du, u, params, t) -> prob.dynamics!(du, u, p_, t)
                )
                sol_ad = OrdinaryDiffEq.solve(
                    ODEProblem(ode_fn, eltype(β_).(u0_), prob.tspan, nothing),
                    prob.ode_solver;
                    saveat = prob.data_times, abstol = 1.0e-7, reltol = 1.0e-7,
                    maxiters = 100000, verbose = _quiet_solve()
                )
                pred = eltype(β_)[]
                for j in 1:n_obs
                    sk = prob.obs_to_state[j]
                    for i in 1:n_t
                        push!(pred, i <= length(sol_ad.t) ? sol_ad[sk, i] : eltype(β_)(0))
                    end
                end
                return pred
            end

            J_ad = try
                ForwardDiff.jacobian(pred_vec, beta_opt)
            catch
                # Fallback to FD if autodiff fails
                pred_base = pred_vec(beta_opt)
                n_data = length(pred_base)
                J_fd = zeros(n_data, n_beta)
                eps_fd = 1.0e-6
                for j in 1:n_beta
                    bp = copy(beta_opt); bp[j] += eps_fd
                    J_fd[:, j] .= (pred_vec(bp) .- pred_base) ./ eps_fd
                end
                J_fd
            end

            y_vec = Float64[]
            for j in 1:n_obs, i in 1:n_t
                push!(y_vec, prob.data_values[i, j])
            end
            mu_vec = Float64.(pred_vec(beta_opt))
            n_data = length(y_vec)

            # Fellner-Schall update on the log-likelihood precision scale:
            # -ll + ∑ λ_k β_k' S_k β_k has data Hessian J'J/obs_var and penalty
            # Hessian 2λ_k S_k, making λ_k dimensionless and scale-invariant.
            JWJ_ll = (J_ad' * J_ad) ./ obs_var
            σ²_hat = sum((y_vec .- mu_vec) .^ 2) / max(n_data - sum(s -> size(s, 1), smooth_mats), 1.0)
            disp_ratio = σ²_hat / obs_var

            for (k, (S, off)) in enumerate(zip(smooth_mats, smooth_offsets))
                np_k = size(S, 1)
                β_k = beta_opt[(off + 1):(off + np_k)]
                bSb = dot(β_k, S * β_k)

                S_full = zeros(n_beta, n_beta)
                for (kk, (Sk, offk)) in enumerate(zip(smooth_mats, smooth_offsets))
                    npk = size(Sk, 1)
                    idx = (offk + 1):(offk + npk)
                    S_full[idx, idx] .+= (2.0 * smooth_lambdas[kk]) .* Sk
                end
                H_hat = JWJ_ll + S_full
                H_inv = _safe_inv(H_hat)

                idx_k = (off + 1):(off + np_k)
                r_k = _rank_penalty(S)
                trHS = tr(H_inv[idx_k, idx_k] * S)
                edf_k = r_k - (2.0 * smooth_lambdas[k]) * trHS
                lam_new = if bSb > 1.0e-30
                    if edf_k > 0
                        lf = 0.5 * disp_ratio * edf_k / bSb
                        isfinite(lf) ? lf : smooth_lambdas[k]
                    else
                        smooth_lambdas[k] / 10.0
                    end
                else
                    smooth_lambdas[k]
                end
                smooth_lambdas[k] = clamp(lam_new, exp(RHO_MIN), exp(RHO_MAX))
                edf_total = clamp(tr(H_inv * JWJ_ll), 1.0, Float64(n_beta))
            end

            if verbose
                println("  FS cycle $fs_cycle: λ = $(round.(smooth_lambdas, sigdigits = 3))")
            end

            # Re-optimize β with updated λ
            result_re = Optim.optimize(
                neg_loglik, fd_gradient, beta_opt,
                Optim.LBFGS(linesearch = LineSearches.BackTracking()),
                Optim.Options(
                    iterations = alg.maxiters ÷ 2, g_tol = 1.0e-6,
                    f_reltol = 1.0e-10, show_trace = false
                );
                inplace = false
            )
            result = result_re
            beta_opt = Optim.minimizer(result_re)
            final_neg_loglik = Optim.minimum(result_re)
        end

        if verbose
            println("  Final λ after FS: $(round.(smooth_lambdas, sigdigits = 3))")
        end
    end

    # Build solution
    p_opt = build_param_struct(prob, beta_opt)

    # Run probabilistic solver at optimal parameters for solution + uncertainty
    function ode_rhs_opt!(du, u, p_unused, t)
        return prob.dynamics!(du, u, p_opt, t)
    end

    u0_opt = Float64.(_resolve_u0(prob, p_opt))
    μ_smooth, Σ_smooth, times = probsolve(
        ode_rhs_opt!, nothing, u0_opt,
        prob.tspan, alg.n_steps, alg.n_deriv, sigma;
        interrogate = alg.interrogate,
        sqrt_filter = alg.sqrt_filter
    )

    # Extract solution at data times and compute data loss
    pred = zeros(n_t, n_obs)
    for i in 1:n_t
        idx = _nearest_grid_index(times, prob.data_times[i])
        idx = clamp(idx, 1, length(times))
        for j in 1:n_obs
            sk = prob.obs_to_state[j]
            pred[i, j] = μ_smooth[idx][sk][1]
        end
    end
    data_loss = weighted_data_loss(prob, pred)

    # Build evaluators
    uf_evals = Dict{Symbol, Any}()
    offset = 0
    for approx in prob.approximators
        np = nparams(approx)
        params_k = beta_opt[(offset + 1):(offset + np)]
        offset += np
        uf_evals[approx.name] = build_evaluator(approx, params_k)
    end

    # Real EDF when smoothing ran (tr(H⁻¹J'WJ) at the final λ);
    # the raw parameter count is correct only for the unpenalized case.
    edf = isnan(edf_total) ? Float64(n_beta) : edf_total
    ca_entries = Pair{Symbol, Any}[]
    offset = 0
    for approx in prob.approximators
        np = nparams(approx)
        push!(ca_entries, approx.name => beta_opt[(offset + 1):(offset + np)])
        offset += np
    end
    params = ComponentArray(NamedTuple(ca_entries))

    # Extract solution uncertainty at observation times
    sol_var = zeros(n_t, n_vars)
    for i in 1:n_t
        idx = _nearest_grid_index(times, prob.data_times[i])
        idx = clamp(idx, 1, length(times))
        for k in 1:n_vars
            sol_var[i, k] = Σ_smooth[idx][k][1, 1]  # variance of zeroth derivative
        end
    end

    if verbose
        println(
            "\nFinal: data_SS=$(round(data_loss, sigdigits = 5)) " *
                "-loglik=$(round(Optim.minimum(result), sigdigits = 5))"
        )
    end

    return PSMSolution(
        params,                           # parameters
        final_neg_loglik,                 # penalized negative loglik at returned β
        data_loss,                        # data_loss
        edf,                              # edf
        Float64.(smooth_lambdas),           # smoothing_params (Fellner-Schall)
        pred,                             # fitted_values
        Float64.(prob.data_values),       # data_values
        Float64.(prob.data_times),        # data_times
        uf_evals,                         # unknown_functions
        (                                 # convergence
            converged = Optim.converged(result),
            iterations = Optim.iterations(result),
            neg_loglik = final_neg_loglik,
            method = alg.method,
            obs_var = obs_var,
            sigma = sigma,
            sol_variance = sol_var,
        )
    )
end
