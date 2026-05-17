###############################################################################
#  riccati_pas.jl
#
#  Julia port of `lqt_sequential_riccati_solve_jax` / `tvlqr` (and the
#  parallel `tvlqr_gpu`) from ../parallel_control/riccati_jax.py.
#
#  Implements the finite-horizon Linear Quadratic Tracking (LQT) Riccati
#  recursion three different ways:
#
#      (1) `tvlqt_sequential`         -- reference backward scan (CPU).
#      (2) `tvlqt_pas_accumulate`     -- parallel associative scan using
#                                         `Base.accumulate` on CPU or
#                                         `CUDA.accumulate` on the GPU.
#      (3) `tvlqt_pas_kernel`         -- custom double-buffered Hillis-Steele
#                                         scan written as a raw CUDA kernel.
#
#  The scan element  E = (A, c, C, p, P)  follows the conditional value
#  function parameterisation of Särkkä & Hassan,
#      "Temporal parallelization of dynamic programming and linear
#       quadratic control" (IEEE TAC, https://ieeexplore.ieee.org/9697418),
#  which is precisely the one used in the JAX reference code.
#
#  Style notes (matches existing julia/ folder):
#   * `nx`, `nu`, `N`  are the state dim, input dim and horizon.
#   * Structs use the capitalised letters Q, R, A, B, M, q, r, c, Qf, qf.
#   * Here we additionally parameterise everything on `{Nx, Nu, T}` so
#     that `StaticArrays` can unroll all block kernels at compile time.
###############################################################################

module RiccatiPAS

using LinearAlgebra
using StaticArrays

export RiccatiElem, identity_elem, ⊕, leaf_elem, terminal_elem,
       tvlqt_sequential, tvlqt_pas_accumulate, tvlqt_pas_kernel,
       tvlqt_constrained_sequential, tvlqt_constrained_pas_accumulate,
       extract_gains, extract_gains_constrained

# CUDA backend is optional -- we gate the GPU code behind `Requires`-style
# lazy loading so the CPU path keeps working without a CUDA install.
const _HAS_CUDA      = Ref(false)
const _HAS_GPUARRAYS = Ref(false)
try
    @eval using CUDA
    _HAS_CUDA[] = CUDA.functional()
catch
    _HAS_CUDA[] = false
end
# GPUArrays is a transitive dep of CUDA.jl; we need it so we can extend
# `GPUArrays.neutral_element` for `⊕` and the flipped scan combiner --
# CUDA's `_accumulate!` calls `neutral_element(op, eltype(A))` internally,
# even when `init` is provided to `accumulate`.
#
# `using GPUArrays` would require it to appear in the active project's
# [deps] (not just in the resolved manifest), and most users will only
# have CUDA listed.  Instead we look GPUArrays up by UUID in
# `Base.loaded_modules` (CUDA has already loaded it transitively) and bind
# it as a module-local const named `GPUArrays`, so the `@eval
# GPUArrays.neutral_element(...) = ...` extensions below work as written.
if _HAS_CUDA[]
    let uuid    = Base.UUID("0c68f7d7-f131-5f86-a1c3-88cf8149b2d7"),
        pkgid   = Base.PkgId(uuid, "GPUArrays"),
        gpu_mod = get(Base.loaded_modules, pkgid, nothing)
        if gpu_mod !== nothing
            Core.eval(@__MODULE__, :(const GPUArrays = $gpu_mod))
            _HAS_GPUARRAYS[] = true
        end
    end
end

###############################################################################
#  Scan element
###############################################################################

"""
    RiccatiElem{Nx, Nu, T}

One element of the parallel associative scan for the LQT Riccati recursion.

Fields correspond to the 5-tuple `(A, b, C, η, J)` used by Särkkä & Hassan,
renamed to `(A, c, C, p, P)` to match the naming in `riccati_jax.py`:

  * `A :: SMatrix{Nx, Nx, T}`  closed-loop dynamics (A - B R⁻¹ Mᵀ at the leaves).
  * `c :: SVector{Nx, T}`      affine drift (c - B R⁻¹ r at the leaves).
  * `C :: SMatrix{Nx, Nx, T}`  symmetric "reachability" term (B R⁻¹ Bᵀ).
  * `p :: SVector{Nx, T}`      linear cost-to-go term (q - M R⁻¹ r).
  * `P :: SMatrix{Nx, Nx, T}`  symmetric Hessian of the cost-to-go (Q - M R⁻¹ Mᵀ).

`Nu` is carried in the type for downstream dispatch but does not appear in
the element itself -- the per-stage input weight `R` is already absorbed
into the leaf via Cholesky solve.
"""
#
# NB: `SMatrix{Nx, Nx, T}` is a UnionAll because the 4th type parameter
# `L = Nx*Nx` (the flat-storage length) is unspecified.  If we use it as a
# field type, the struct itself becomes non-isbits and `CuArray` refuses
# to allocate a vector of `RiccatiElem`.  We therefore carry `L` explicitly
# as a 4th parameter on `RiccatiElem` so the field types are concrete and
# `isbitstype(RiccatiElem{Nx, Nu, T, L}) == true`.  A 3-parameter
# convenience constructor below auto-fills `L = Nx*Nx` so user code keeps
# writing `RiccatiElem{Nx, Nu, T}(...)`.
struct RiccatiElem{Nx, Nu, T <: AbstractFloat, L}
    A::SMatrix{Nx, Nx, T, L}
    c::SVector{Nx, T}
    C::SMatrix{Nx, Nx, T, L}
    p::SVector{Nx, T}
    P::SMatrix{Nx, Nx, T, L}
end

# --- constructors / conveniences --------------------------------------------

@inline function RiccatiElem{Nx, Nu, T}(A, c, C, p, P) where {Nx, Nu, T}
    L = Nx * Nx
    return RiccatiElem{Nx, Nu, T, L}(
        SMatrix{Nx, Nx, T, L}(A),
        SVector{Nx, T}(c),
        SMatrix{Nx, Nx, T, L}(C),
        SVector{Nx, T}(p),
        SMatrix{Nx, Nx, T, L}(P),
    )
end

"""
    identity_elem(::Type{RiccatiElem{Nx, Nu, T}})

Two-sided identity for `⊕`.  Combining with this element on either side
returns the other operand unchanged.  Derivation (with e_id on the right,
subscript _l is "prev", _r is "next" in JAX convention):

    A_r = I, c_r = 0, C_r = 0, p_r = 0, P_r = 0
    ⇒ ArIClPr_inv  = I · (I + C_l · 0)⁻¹   = I
      AlTIPrCl_inv = A_lᵀ · (I + 0 · C_l)⁻¹ = A_lᵀ
      A_new  = I · A_l                = A_l
      c_new  = I · (c_l - C_l · 0) + 0 = c_l
      C_new  = I · C_l · Iᵀ + 0        = C_l
      p_new  = A_lᵀ · (0 + 0 · c_l) + p_l = p_l
      P_new  = A_lᵀ · 0 · A_l + P_l     = P_l

so the identity is  (A=I, c=0, C=0, p=0, P=0).  Symmetric on the left.
"""
@inline function identity_elem(::Type{RiccatiElem{Nx, Nu, T}}) where {Nx, Nu, T}
    return RiccatiElem{Nx, Nu, T}(
        SMatrix{Nx, Nx, T}(I),
        zeros(SVector{Nx, T}),
        zeros(SMatrix{Nx, Nx, T}),
        zeros(SVector{Nx, T}),
        zeros(SMatrix{Nx, Nx, T}),
    )
end

###############################################################################
#  Associative operator  ⊕
###############################################################################

"""
    l ⊕ r  ::  RiccatiElem -> RiccatiElem -> RiccatiElem

Associative combiner from Eq. (27)-(31) of Särkkä & Hassan (2022).  Given
two stage elements `l = (A_l, c_l, C_l, p_l, P_l)` and
`r = (A_r, c_r, C_r, p_r, P_r)`, the merged element is:

    (I + C_l P_r)⁻¹  appears once right-multiplied by A_r (call it `Kr`)
    (I + P_r C_l)⁻¹  appears once right-multiplied by A_lᵀ  (call it `Kl`)

    A_new = Kr · A_l
    c_new = Kr · (c_l - C_l p_r) + c_r
    C_new = Kr · C_l · A_rᵀ + C_r             (remains symmetric)
    p_new = Kl · (p_r + P_r c_l) + p_l
    P_new = Kl · P_r · A_l + P_l              (remains symmetric)

The two `I + ·`-shifted inverses are always well-posed because both
`C_l, P_r ⪰ 0` (they are Gramians of the cost-to-go parametrisation), so
their product has non-negative spectrum and `I + CP` is non-singular.

All arithmetic is done on `SMatrix` / `SVector`, so `StaticArrays` fuses and
unrolls the block ops and the result has zero heap allocation.
"""
###############################################################################
#  GPU-safe matrix right-divide
#
#  StaticArrays' `_solve_general` falls back to `Matrix(a) \ b` (LAPACK,
#  heap-allocating) for matrices larger than 14×14.  That is invalid inside
#  CUDA kernels.  `_gpu_rdiv(A, B)` computes `A / B` (= `A * B⁻¹`) via an
#  `MMatrix`-based partial-pivoting Gaussian elimination that is entirely
#  allocation-free and works for any static size on both CPU and GPU.
###############################################################################

@inline function _static_square_solve(A::SMatrix{N,N,T},
                                      B::SMatrix{N,M,T}) where {N,M,T}
    # Solve A X = B.  Augmented system [A|B] is stored in a stack MMatrix.
    Ab = MMatrix{N, N+M, T}(undef)
    @inbounds for i in 1:N
        for j in 1:N;  Ab[i, j]   = A[i, j]; end
        for j in 1:M;  Ab[i, N+j] = B[i, j]; end
    end
    # Forward elimination with partial pivoting
    @inbounds for k in 1:N
        pvt = k
        mx  = abs(Ab[k, k])
        for i in k+1:N
            v = abs(Ab[i, k])
            if v > mx; mx = v; pvt = i; end
        end
        if pvt != k
            for j in 1:N+M
                Ab[k, j], Ab[pvt, j] = Ab[pvt, j], Ab[k, j]
            end
        end
        inv_kk = inv(Ab[k, k])
        for i in k+1:N
            fac     = Ab[i, k] * inv_kk
            Ab[i,k] = zero(T)
            for j in k+1:N+M
                Ab[i, j] -= fac * Ab[k, j]
            end
        end
    end
    # Back substitution (overwrites right half of Ab with solution columns)
    @inbounds for j in 1:M
        for i in N:-1:1
            s = Ab[i, N+j]
            for l in i+1:N
                s -= Ab[i, l] * Ab[l, N+j]
            end
            Ab[i, N+j] = s / Ab[i, i]
        end
    end
    res = MMatrix{N, M, T}(undef)
    @inbounds for j in 1:M, i in 1:N
        res[i, j] = Ab[i, N+j]
    end
    return SMatrix{N, M, T}(res)
end

# A / B  ≡  (B' \ A')'  -- uses _static_square_solve, no LAPACK
@inline function _gpu_rdiv(A::SMatrix{M,N,T}, B::SMatrix{N,N,T}) where {M,N,T}
    Xt = _static_square_solve(SMatrix{N,N,T}(B'), SMatrix{N,M,T}(A'))
    return SMatrix{M,N,T}(Xt')
end

@inline function ⊕(l::RiccatiElem{Nx, Nu, T},
                   r::RiccatiElem{Nx, Nu, T}) where {Nx, Nu, T}
    Iₙ = SMatrix{Nx, Nx, T}(I)

    # Right-divides: use _gpu_rdiv so the kernel stays LAPACK-free for any Nx.
    # StaticArrays / falls back to LAPACK for matrices larger than 14×14.
    Kr = _gpu_rdiv(r.A,                    Iₙ + l.C * r.P)  # A_r · (I + C_l P_r)⁻¹
    Kl = _gpu_rdiv(SMatrix{Nx,Nx,T}(l.A'), Iₙ + r.P * l.C)  # A_lᵀ · (I + P_r C_l)⁻¹

    A_new = Kr * l.A
    c_new = Kr * (l.c - l.C * r.p) + r.c
    C_new = Kr * l.C * r.A' + r.C
    p_new = Kl * (r.p + r.P * l.c) + l.p
    P_new = Kl * r.P * l.A + l.P

    # Cheap symmetrisation: keeps the Gramians numerically PSD across log T
    # levels of the scan.
    C_new = T(0.5) * (C_new + C_new')
    P_new = T(0.5) * (P_new + P_new')

    return RiccatiElem{Nx, Nu, T}(A_new, c_new, C_new, p_new, P_new)
end

###############################################################################
#  Leaf builder -- exactly the (A - B R⁻¹ Mᵀ, c - B R⁻¹ r, ...) of JAX
###############################################################################

"""
    leaf_elem(Ak, Bk, Qk, Rk, Mk, qk, rk, ck, ::Val{Nu}) -> RiccatiElem

Build one scan element from stage matrices.  `Rk` is inverted via a Cholesky
factorisation (`cholesky(Rk) \\ I`) which for small `Nu` stays fully
unrolled by StaticArrays.
"""
@inline function leaf_elem(Ak::SMatrix{Nx, Nx, T},
                           Bk::SMatrix{Nx, Nu, T},
                           Qk::SMatrix{Nx, Nx, T},
                           Rk::SMatrix{Nu, Nu, T},
                           Mk::SMatrix{Nx, Nu, T},
                           qk::SVector{Nx, T},
                           rk::SVector{Nu, T},
                           ck::SVector{Nx, T}) where {Nx, Nu, T}
    Iu = SMatrix{Nu, Nu, T}(I)
    Rinv   = Rk \ Iu                       # SPD solve, stays on stack
    BRinv  = Bk * Rinv
    MRinv  = Mk * Rinv

    A_tilde = Ak - BRinv * Mk'
    c_tilde = ck - BRinv * rk
    C       = BRinv * Bk'
    p_leaf  = qk - MRinv * rk
    P_leaf  = Qk - MRinv * Mk'

    # Force symmetry explicitly (JAX relies on the scan to preserve it).
    C      = T(0.5) * (C + C')
    P_leaf = T(0.5) * (P_leaf + P_leaf')

    return RiccatiElem{Nx, Nu, T}(A_tilde, c_tilde, C, p_leaf, P_leaf)
end

"""
    terminal_elem(QT, qT, ::Type{RiccatiElem{Nx,Nu,T}}) -> RiccatiElem

The terminal (right-most) element of the reverse scan.  JAX pads with
`A = c = C = 0`, `p = qT`, `P = QT`.
"""
@inline function terminal_elem(QT::SMatrix{Nx, Nx, T},
                               qT::SVector{Nx, T},
                               ::Type{RiccatiElem{Nx, Nu, T}}) where {Nx, Nu, T}
    return RiccatiElem{Nx, Nu, T}(
        zeros(SMatrix{Nx, Nx, T}),
        zeros(SVector{Nx, T}),
        zeros(SMatrix{Nx, Nx, T}),
        qT,
        T(0.5) * (QT + QT'),
    )
end

###############################################################################
#  Input packing helpers (Array-of-structs for host / GPU memory)
###############################################################################

"""
    build_leaves(Q, q, R, r, M, A, B, c, ::Val{Nx}, ::Val{Nu}, ::Type{T})

Construct the `T+1` element vector of `RiccatiElem` that feeds the scan.

Inputs follow the JAX shapes:
    Q, q   : [T+1, nx, nx], [T+1, nx]
    R, r   : [T, nu, nu],   [T, nu]
    M      : [T, nx, nu]
    A, B   : [T, nx, nx],   [T, nx, nu]
    c      : [T, nx]

The returned vector is indexed 1..T+1 with element T+1 being the terminal
cost block.
"""
function build_leaves(Q, q, R, r, M, A, B, c,
                      ::Val{Nx}, ::Val{Nu}, ::Type{T}) where {Nx, Nu, T}
    Thorizon = size(Q, 1) - 1
    # Concrete eltype (4-param, including L = Nx*Nx) so the resulting Vector
    # is `isbits`-stored and can be moved to a `CuArray` without boxing.
    elems = Vector{RiccatiElem{Nx, Nu, T, Nx * Nx}}(undef, Thorizon + 1)
    @inbounds for k in 1:Thorizon
        Ak = SMatrix{Nx, Nx, T}(view(A, k, :, :))
        Bk = SMatrix{Nx, Nu, T}(view(B, k, :, :))
        Qk = SMatrix{Nx, Nx, T}(view(Q, k, :, :))
        Rk = SMatrix{Nu, Nu, T}(view(R, k, :, :))
        Mk = SMatrix{Nx, Nu, T}(view(M, k, :, :))
        qk = SVector{Nx, T}(view(q, k, :))
        rk = SVector{Nu, T}(view(r, k, :))
        ck = SVector{Nx, T}(view(c, k, :))
        elems[k] = leaf_elem(Ak, Bk, Qk, Rk, Mk, qk, rk, ck)
    end
    QT = SMatrix{Nx, Nx, T}(view(Q, Thorizon + 1, :, :))
    qT = SVector{Nx, T}(view(q, Thorizon + 1, :))
    elems[Thorizon + 1] = terminal_elem(QT, qT, RiccatiElem{Nx, Nu, T})
    return elems
end

###############################################################################
#  (1) Sequential reference -- direct translation of `tvlqr`
###############################################################################

@inline function _lqr_step(P::SMatrix{Nx, Nx, T}, p::SVector{Nx, T},
                           Qk, qk, Rk, rk, Mk, Ak, Bk, ck) where {Nx, T}
    symm(X) = T(0.5) * (X + X')

    AtP   = Ak' * P
    AtPA  = symm(AtP * Ak)
    BtP   = Bk' * P
    BtPA  = BtP * Ak

    H = BtPA + Mk'
    h = Bk' * p + BtP * ck + rk

    G = symm(Rk + BtP * Bk)

    # Hand-rolled SPD solve: [K k] = -G⁻¹ [H h]
    Ginv_H = G \ H
    Ginv_h = G \ h
    K = -Ginv_H
    κ = -Ginv_h

    Pn = symm(Qk + AtPA + K' * H)
    pn = qk + Ak' * p + AtP * ck + K' * h
    return K, κ, Pn, pn
end

"""
    tvlqt_sequential(Q, q, R, r, M, A, B, c; Nx, Nu, T)

Reference backward Riccati recursion.  Returns `(K, k, P, p)`:

    K : [T, nu, nx]   time-varying feedback gain
    k : [T, nu]       affine term (u_t = K[t] x_t + k[t])
    P : [T+1, nx, nx] cost-to-go quadratic
    p : [T+1, nx]     cost-to-go linear
"""
function tvlqt_sequential(Q, q, R, r, M, A, B, c;
                          Nx::Int = size(Q, 2),
                          Nu::Int = size(R, 2),
                          T::Type = eltype(Q))
    Thorizon = size(Q, 1) - 1

    P = SMatrix{Nx, Nx, T}(view(Q, Thorizon + 1, :, :))
    p = SVector{Nx, T}(view(q, Thorizon + 1, :))
    P = T(0.5) * (P + P')

    Ks = Array{T}(undef, Thorizon, Nu, Nx)
    ks = Array{T}(undef, Thorizon, Nu)
    Ps = Array{T}(undef, Thorizon + 1, Nx, Nx)
    ps = Array{T}(undef, Thorizon + 1, Nx)

    Ps[Thorizon + 1, :, :] .= P
    ps[Thorizon + 1, :]    .= p

    @inbounds for k in Thorizon:-1:1
        Ak = SMatrix{Nx, Nx, T}(view(A, k, :, :))
        Bk = SMatrix{Nx, Nu, T}(view(B, k, :, :))
        Qk = SMatrix{Nx, Nx, T}(view(Q, k, :, :))
        Rk = SMatrix{Nu, Nu, T}(view(R, k, :, :))
        Mk = SMatrix{Nx, Nu, T}(view(M, k, :, :))
        qk = SVector{Nx, T}(view(q, k, :))
        rk = SVector{Nu, T}(view(r, k, :))
        ck = SVector{Nx, T}(view(c, k, :))

        K, κ, P, p = _lqr_step(P, p, Qk, qk, Rk, rk, Mk, Ak, Bk, ck)

        Ks[k, :, :] .= K
        ks[k, :]    .= κ
        Ps[k, :, :] .= P
        ps[k, :]    .= p
    end
    return Ks, ks, Ps, ps
end

###############################################################################
#  Gain extraction from a solved (P, p) sequence
###############################################################################

"""
    extract_gains(P, p, Q, q, R, r, M, A, B, c, ::Val{Nx}, ::Val{Nu}, ::Type{T})

After the PAS gives us `P[t], p[t]` for t = 1..T+1, compute the gains
`K[t], k[t]` per stage.  This is the `getKs` step in `tvlqr_gpu`.
"""
function extract_gains(P, p, Q, q, R, r, M, A, B, c,
                       ::Val{Nx}, ::Val{Nu}, ::Type{T}) where {Nx, Nu, T}
    Thorizon = size(P, 1) - 1
    Ks = Array{T}(undef, Thorizon, Nu, Nx)
    ks = Array{T}(undef, Thorizon, Nu)
    @inbounds for k in 1:Thorizon
        Ak = SMatrix{Nx, Nx, T}(view(A, k, :, :))
        Bk = SMatrix{Nx, Nu, T}(view(B, k, :, :))
        Rk = SMatrix{Nu, Nu, T}(view(R, k, :, :))
        Mk = SMatrix{Nx, Nu, T}(view(M, k, :, :))
        rk = SVector{Nu, T}(view(r, k, :))
        ck = SVector{Nx, T}(view(c, k, :))
        Pk1 = SMatrix{Nx, Nx, T}(view(P, k + 1, :, :))
        pk1 = SVector{Nx, T}(view(p, k + 1, :))

        BtP  = Bk' * Pk1
        BtPA = BtP * Ak
        H    = BtPA + Mk'
        h    = Bk' * pk1 + BtP * ck + rk
        G    = Rk + BtP * Bk

        Ginv_H = G \ H
        Ginv_h = G \ h
        K = -Ginv_H
        κ = -Ginv_h

        Ks[k, :, :] .= K
        ks[k, :]    .= κ
    end
    return Ks, ks
end

"""
    extract_gains_constrained(P, p, Q, q, R, r, M, A, B, c,
                              hx, hu, h_bar, ::Val{Nx}, ::Val{Nu}, ::Val{Nh}, ::Type{T})

Constrained analogue: at each stage we additionally enforce
`hx[t]·x_t + hu[t]·u_t + h_bar[t] = 0`.  Follows
`constrained_lqr_step` / `tvlqr_gpu_constrained` in riccati_jax.py.

Returns `(Π, π, K_eq, k_eq)` where the control law is
    u_t = Π[t] x_t + π[t],
and the Lagrange-multiplier style feedbacks are
    λ_t = K_eq[t] x_t + k_eq[t].
"""
function extract_gains_constrained(P, p, Q, q, R, r, M, A, B, c,
                                   hx, hu, h_bar,
                                   ::Val{Nx}, ::Val{Nu}, ::Val{Nh},
                                   ::Type{T}) where {Nx, Nu, Nh, T}
    Thorizon = size(P, 1) - 1
    Πs  = Array{T}(undef, Thorizon, Nu, Nx)
    πs  = Array{T}(undef, Thorizon, Nu)
    Keq = Array{T}(undef, Thorizon, Nh, Nx)
    keq = Array{T}(undef, Thorizon, Nh)

    Ih = SMatrix{Nh, Nh, T}(I)
    @inbounds for k in 1:Thorizon
        Ak  = SMatrix{Nx, Nx, T}(view(A, k, :, :))
        Bk  = SMatrix{Nx, Nu, T}(view(B, k, :, :))
        Rk  = SMatrix{Nu, Nu, T}(view(R, k, :, :))
        Mk  = SMatrix{Nx, Nu, T}(view(M, k, :, :))
        rk  = SVector{Nu, T}(view(r, k, :))
        ck  = SVector{Nx, T}(view(c, k, :))
        hxk = SMatrix{Nh, Nx, T}(view(hx, k, :, :))
        huk = SMatrix{Nh, Nu, T}(view(hu, k, :, :))
        hbk = SVector{Nh, T}(view(h_bar, k, :))
        Pk1 = SMatrix{Nx, Nx, T}(view(P, k + 1, :, :))
        pk1 = SVector{Nx, T}(view(p, k + 1, :))

        BtP  = Bk' * Pk1
        BtPA = BtP * Ak
        H    = BtPA + Mk'
        h    = Bk' * pk1 + BtP * ck + rk
        G    = Rk + BtP * Bk

        # Woodbury-style null-space projection (see constrained_lqr_step):
        ψ        = G \ huk'              # ψ = G⁻¹ huᵀ
        Quu_bar  = (huk * ψ) \ Ih        # (hu · ψ)⁻¹

        K = G \ H
        κ = G \ h
        κs = hbk - huk * κ
        Ks = hxk - huk * K
        π  = κ + (κs' * Quu_bar * ψ')'
        Π  = K + (Ks' * Quu_bar * ψ')'

        Πs[k, :, :]  .= Π
        πs[k, :]     .= π
        Keq[k, :, :] .= Quu_bar * Ks
        keq[k, :]    .= Quu_bar * κs
    end
    return Πs, πs, Keq, keq
end

###############################################################################
#  (2) Parallel associative scan via `accumulate`
#
#  Works on CPU (Base.accumulate) and on the GPU (CUDA.accumulate) because
#  `RiccatiElem` is an isbits type.
###############################################################################

"""
    _pas_combine_flipped(prev, nxt)

Top-level (NOT closure) flipped wrapper around `⊕` used by
`pas_scan_accumulate` in the reverse branch.  Lives at top level so its
type is stable — that is required for registering
`GPUArrays.neutral_element(::typeof(_pas_combine_flipped), ...)` below.

`Base.accumulate` is a left-fold: `out[i] = op(out[i-1], xs[i])`.  On the
reversed leaf vector `[terminal, leaf_{T-1}, ..., leaf_0]`, `out[i-1]` is
the later-side accumulator and `xs[i]` is the next earlier leaf.  Our
`⊕(l, r)` follows the JAX convention `l = earlier, r = later`, so the
correct call is `xs[i] ⊕ out[i-1]` — i.e. `nxt ⊕ prev`.
"""
@inline _pas_combine_flipped(prev::RiccatiElem, nxt::RiccatiElem) = nxt ⊕ prev

# --- GPUArrays.neutral_element registration --------------------------------
#
# CUDA's `_accumulate!` always queries `GPUArrays.neutral_element(op, eltype(A))`
# for the segmented (block-wise) GPU scan, regardless of whether the user
# passed `init`.  `identity_elem` is the two-sided identity for `⊕`, and
# since `_pas_combine_flipped` is just `⊕` with operands flipped, the same
# identity is neutral for it too (`⊕(x, id) = x` and `⊕(id, x) = x`).
if _HAS_GPUARRAYS[]
    @eval GPUArrays.neutral_element(::typeof(⊕),
                                    ::Type{RiccatiElem{Nx, Nu, T, L}}) where {Nx, Nu, T, L} =
        identity_elem(RiccatiElem{Nx, Nu, T})
    @eval GPUArrays.neutral_element(::typeof(_pas_combine_flipped),
                                    ::Type{RiccatiElem{Nx, Nu, T, L}}) where {Nx, Nu, T, L} =
        identity_elem(RiccatiElem{Nx, Nu, T})
end

"""
    pas_scan_accumulate(elems; reverse=true)

Inclusive associative scan of `elems` under `⊕`.  When `reverse == true`,
the scan is right-to-left (matching `lax.associative_scan(..., reverse=True)`).
Dispatches on `typeof(elems)`:

  * `Vector{RiccatiElem}` -> `Base.accumulate`
  * `CuVector{RiccatiElem}` (if CUDA loaded) -> `pas_scan_kernel!`
    (the custom Hillis-Steele kernel; `CUDA.accumulate` is not used because
    its segmented scan reorders operands in a way that's incorrect for our
    non-commutative `⊕`).

The reverse branch uses `_pas_combine_flipped` (see its docstring) to
restore the `⊕(earlier, later)` argument order under a left-fold scan
applied to the reversed input.

`init = identity_elem(...)` is passed on the CPU path; it is a no-op
since the identity is two-sided for `⊕` (and hence for the flipped
wrapper), but `Base.accumulate` requires it for the inclusive form.
"""
function pas_scan_accumulate(elems::AbstractVector{RiccatiElem{Nx, Nu, T, L}};
                             reverse::Bool = true) where {Nx, Nu, T, L}
    id = identity_elem(RiccatiElem{Nx, Nu, T})
    if reverse
        rev = Base.reverse(elems)
        out = accumulate(_pas_combine_flipped, rev; init = id)
        return Base.reverse(out)
    else
        return accumulate(⊕, elems; init = id)
    end
end

"""
    tvlqt_pas_accumulate(Q, q, R, r, M, A, B, c; Nx, Nu, T, backend=:cpu)

Parallel solve using `accumulate`.  `backend ∈ (:cpu, :cuda)`.

Returns `(K, k, P, p)` matching `tvlqt_sequential`.
"""
function tvlqt_pas_accumulate(Q, q, R, r, M, A, B, c;
                              Nx::Int = size(Q, 2),
                              Nu::Int = size(R, 2),
                              T::Type = eltype(Q),
                              backend::Symbol = :cpu)
    leaves = build_leaves(Q, q, R, r, M, A, B, c, Val(Nx), Val(Nu), T)

    if backend === :cuda
        _HAS_CUDA[] || error("CUDA backend requested but CUDA.jl is not functional.")
        d_leaves  = CuArray(leaves)          # Vector{RiccatiElem} -> CuVector
        d_scanned = pas_scan_accumulate(d_leaves; reverse = true)
        scanned   = Array(d_scanned)
    elseif backend === :cpu
        scanned = pas_scan_accumulate(leaves; reverse = true)
    else
        error("backend must be :cpu or :cuda (got $backend)")
    end

    Thorizon = size(Q, 1) - 1
    Ps = Array{T}(undef, Thorizon + 1, Nx, Nx)
    ps = Array{T}(undef, Thorizon + 1, Nx)
    @inbounds for k in 1:Thorizon + 1
        Ps[k, :, :] .= scanned[k].P
        ps[k, :]    .= scanned[k].p
    end
    Ks, ks = extract_gains(Ps, ps, Q, q, R, r, M, A, B, c, Val(Nx), Val(Nu), T)
    return Ks, ks, Ps, ps
end

"""
    tvlqt_constrained_pas_accumulate(Q, q, R, r, M, A, B, c, hx, hu, h_bar; ...)

Constrained LQT using the accumulate-backed scan.  The scan operator is
identical to the unconstrained case (the constraint enters only through
the per-stage gain extraction); see `extract_gains_constrained`.
"""
function tvlqt_constrained_pas_accumulate(Q, q, R, r, M, A, B, c,
                                          hx, hu, h_bar;
                                          Nx::Int = size(Q, 2),
                                          Nu::Int = size(R, 2),
                                          Nh::Int = size(hx, 2),
                                          T::Type = eltype(Q),
                                          backend::Symbol = :cpu)
    Ks_dummy, ks_dummy, Ps, ps =
        tvlqt_pas_accumulate(Q, q, R, r, M, A, B, c;
                             Nx = Nx, Nu = Nu, T = T, backend = backend)
    Π, π, Keq, keq = extract_gains_constrained(
        Ps, ps, Q, q, R, r, M, A, B, c, hx, hu, h_bar,
        Val(Nx), Val(Nu), Val(Nh), T,
    )
    return Π, π, Ps, ps, Keq, keq
end

"""
    tvlqt_constrained_sequential(Q, q, R, r, M, A, B, c, hx, hu, h_bar; ...)

Sequential reference for the constrained solver.  Mirrors the unconstrained
one but uses the constrained gain update at every step, so it runs the
Woodbury correction online.
"""
function tvlqt_constrained_sequential(Q, q, R, r, M, A, B, c,
                                      hx, hu, h_bar;
                                      Nx::Int = size(Q, 2),
                                      Nu::Int = size(R, 2),
                                      Nh::Int = size(hx, 2),
                                      T::Type = eltype(Q))
    Thorizon = size(Q, 1) - 1

    P = SMatrix{Nx, Nx, T}(view(Q, Thorizon + 1, :, :))
    p = SVector{Nx, T}(view(q, Thorizon + 1, :))
    P = T(0.5) * (P + P')

    Πs  = Array{T}(undef, Thorizon, Nu, Nx)
    πs  = Array{T}(undef, Thorizon, Nu)
    Ps  = Array{T}(undef, Thorizon + 1, Nx, Nx)
    ps  = Array{T}(undef, Thorizon + 1, Nx)
    Keq = Array{T}(undef, Thorizon, Nh, Nx)
    keq = Array{T}(undef, Thorizon, Nh)

    Ps[Thorizon + 1, :, :] .= P
    ps[Thorizon + 1, :]    .= p

    Ih = SMatrix{Nh, Nh, T}(I)
    @inbounds for k in Thorizon:-1:1
        Ak  = SMatrix{Nx, Nx, T}(view(A, k, :, :))
        Bk  = SMatrix{Nx, Nu, T}(view(B, k, :, :))
        Qk  = SMatrix{Nx, Nx, T}(view(Q, k, :, :))
        Rk  = SMatrix{Nu, Nu, T}(view(R, k, :, :))
        Mk  = SMatrix{Nx, Nu, T}(view(M, k, :, :))
        qk  = SVector{Nx, T}(view(q, k, :))
        rk  = SVector{Nu, T}(view(r, k, :))
        ck  = SVector{Nx, T}(view(c, k, :))
        hxk = SMatrix{Nh, Nx, T}(view(hx, k, :, :))
        huk = SMatrix{Nh, Nu, T}(view(hu, k, :, :))
        hbk = SVector{Nh, T}(view(h_bar, k, :))

        AtP  = Ak' * P
        AtPA = AtP * Ak
        BtP  = Bk' * P
        BtPA = BtP * Ak
        H    = BtPA + Mk'
        h    = Bk' * p + BtP * ck + rk
        G    = Rk + BtP * Bk

        ψ       = G \ huk'
        Quu_bar = (huk * ψ) \ Ih

        K = G \ H
        κ = G \ h
        κs = hbk - huk * κ
        Ks = hxk - huk * K
        π  = κ + (κs' * Quu_bar * ψ')'
        Π  = K + (Ks' * Quu_bar * ψ')'

        Pn = Qk + AtPA + (Π' * G - T(2) * H') * Π
        pn = qk + Ak' * p + Π' * (G * π - h) - H' * π
        Pn = T(0.5) * (Pn + Pn')

        Πs[k, :, :]  .= Π
        πs[k, :]     .= π
        Ps[k, :, :]  .= Pn
        ps[k, :]     .= pn
        Keq[k, :, :] .= Quu_bar * Ks
        keq[k, :]    .= Quu_bar * κs

        P, p = Pn, pn
    end
    return Πs, πs, Ps, ps, Keq, keq
end

###############################################################################
#  (3) Custom CUDA kernel -- double-buffered Hillis-Steele scan
#
#  Compiled only when CUDA.jl is available.  We keep the kernels outside
#  the conditional so the file still parses without CUDA; they'll simply
#  not be callable on non-GPU hosts.
#
#  Strategy: classic double-buffered scan with `log2(n)` kernel launches.
#  At each step `d`, each thread i with i > d writes `dst[i] = src[i-d] ⊕
#  src[i]`, else `dst[i] = src[i]`.  Buffers are swapped between launches
#  and the final result is copied back if needed.  This is the canonical
#  PAS pattern for GPUs when `sizeof(RiccatiElem)` is too large for
#  shared-memory single-block Blelloch (typical for nx > ~3).
#
#  Work: O(n log n).  Depth: O(log n) kernel launches.
###############################################################################

if _HAS_CUDA[]

function _hillis_steele_kernel!(dst, src, d::Int, n::Int)
    # NB on operand order: the surrounding driver (pas_scan_kernel!) feeds us
    # `Base.reverse(elems)`, so `src[i]` is the *earlier*-time stage and
    # `src[i-d]` is the *later*-time stage.  Our `⊕(l, r)` expects
    # `l = earlier, r = later`; hence `src[i] ⊕ src[i-d]`.  The previous
    # `src[i-d] ⊕ src[i]` had operands flipped, which collapsed every
    # output to the terminal element (cf. the `pas_scan_accumulate` fix).
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= n
        if i > d
            @inbounds dst[i] = src[i] ⊕ src[i - d]
        else
            @inbounds dst[i] = src[i]
        end
    end
    return nothing
end

"""
    pas_scan_kernel!(elems::CuVector{RiccatiElem}; reverse=true)

In-place parallel associative scan using a hand-written CUDA kernel.
Returns the inclusive scan of `elems` under `⊕`, with the same
left-to-right convention as `pas_scan_accumulate`.
"""
function pas_scan_kernel!(elems::CuVector{RiccatiElem{Nx, Nu, T, L}};
                          rev::Bool = true) where {Nx, Nu, T, L}
    n = length(elems)
    n <= 1 && return elems

    # Reverse view for right-to-left scan; reversed back at the end.
    # `Base.reverse` is extended by CUDA.jl for CuVector and runs a kernel.
    work = rev ? Base.reverse(elems) : copy(elems)
    tmp  = similar(work)

    threads = 256
    blocks  = cld(n, threads)

    d = 1
    src, dst = work, tmp
    while d < n
        @cuda threads = threads blocks = blocks _hillis_steele_kernel!(dst, src, d, n)
        src, dst = dst, src
        d <<= 1
    end

    return rev ? Base.reverse(src) : src
end

# --- CuVector specialization of pas_scan_accumulate ------------------------
#
# `CUDA.accumulate` (the segmented GPU scan in GPUArrays) hands operands to a
# user-supplied non-commutative op in an order our flipped wrapper can't
# correct, even with `neutral_element` registered: empirically `Pg` diverges
# from the CPU PAS result at horizon 32 while the custom Hillis-Steele
# kernel's `Pk` matches `Pp` to ~1e-15.  When the input lives on a CuArray,
# route `pas_scan_accumulate` through `pas_scan_kernel!` so callers of
# `tvlqt_pas_accumulate(...; backend = :cuda)` get a correct result.
function pas_scan_accumulate(elems::CuArray{RiccatiElem{Nx, Nu, T, L}, 1};
                             reverse::Bool = true) where {Nx, Nu, T, L}
    return pas_scan_kernel!(elems; rev = reverse)
end

"""
    tvlqt_pas_kernel(Q, q, R, r, M, A, B, c; Nx, Nu, T)

End-to-end solve using the custom CUDA scan kernel.  Inputs can be
regular arrays; they are transferred to the device internally.  Returns
host arrays `(K, k, P, p)`.
"""
function tvlqt_pas_kernel(Q, q, R, r, M, A, B, c;
                          Nx::Int = size(Q, 2),
                          Nu::Int = size(R, 2),
                          T::Type = eltype(Q))
    _HAS_CUDA[] || error("tvlqt_pas_kernel requires a functional CUDA install.")
    leaves   = build_leaves(Q, q, R, r, M, A, B, c, Val(Nx), Val(Nu), T)
    d_leaves = CuArray(leaves)
    d_scan   = pas_scan_kernel!(d_leaves; rev = true)
    scanned  = Array(d_scan)

    Thorizon = size(Q, 1) - 1
    Ps = Array{T}(undef, Thorizon + 1, Nx, Nx)
    ps = Array{T}(undef, Thorizon + 1, Nx)
    @inbounds for k in 1:Thorizon + 1
        Ps[k, :, :] .= scanned[k].P
        ps[k, :]    .= scanned[k].p
    end
    Ks, ks = extract_gains(Ps, ps, Q, q, R, r, M, A, B, c, Val(Nx), Val(Nu), T)
    return Ks, ks, Ps, ps
end

else  # no CUDA

function pas_scan_kernel!(elems; kwargs...)
    error("CUDA.jl is not functional on this host; tvlqt_pas_kernel is unavailable.")
end

function tvlqt_pas_kernel(args...; kwargs...)
    error("CUDA.jl is not functional on this host; tvlqt_pas_kernel is unavailable.")
end

end # if _HAS_CUDA

end # module RiccatiPAS
