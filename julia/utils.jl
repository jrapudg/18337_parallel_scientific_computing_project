using Printf
import ForwardDiff as FD

function newton(residual::Function, step::Function, z_guess; num_pos = nothing, verbose = true, max_iters = 200, tol = 1e-8)
    # Do Newton on the residual
    r = residual(z_guess)
    αs = 1 ./(2 .^LinRange(0, 9, 10))
    for iter = 1:max_iters
        Δz, dr_dz, _ = step(z_guess, r)
        α = αs[findfirst([norm(residual(z_guess + α*Δz)) < norm(r) for α in αs])]
        z_guess = z_guess + α*Δz
        r = residual(z_guess)

        if verbose
            @printf "iter = %d\tr = %1.2e\tcond(dr_dz) = %1.2e\tα = %1.2e\n" iter norm(r, Inf) cond(dr_dz) α #sum(eig .>= 1e-8) sum(abs.(eig) .< 1e-8) sum(eig .<= 1e-8)
        end
        
        if norm(r, Inf) < tol
            break
        elseif iter == max_iters
            @warn @sprintf("Residual for iter = %d did not converge, ||r|| = %1.2e", iter, norm(r, Inf))
        end
    end
    return z_guess
end