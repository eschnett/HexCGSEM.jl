# Constrained (mortar) elliptic solves. Given the constraint operator `C`
# (`u_full = C·u_indep`, from `build_constraints`) the global SPD system is
# reduced to the independent DOFs as the Galerkin product `Cᵀ K C`, solved with
# Dirichlet data, and lifted back. With `C === nothing` (conforming mesh) these
# fall back to the unconstrained `solve_dirichlet` / `solve_dirichlet_cg`.
#
# Two backends, mirroring the conforming pair:
#   * `solve_dirichlet_mortar`    — assemble `K`, form `Cᵀ K C`, sparse Cholesky.
#   * `solve_dirichlet_cg_mortar` — never assemble `K`: apply `Cᵀ K C` matrix-free
#                                   through the DOF map, Jacobi-preconditioned CG.

using HexMeshes: Mesh
using SparseArrays: SparseMatrixCSC, sparse
using LinearAlgebra: LinearAlgebra, Diagonal, mul!, transpose
using Krylov: cg

# Map a global-DOF Dirichlet dictionary to the independent-DOF column space.
function _dirichlet_to_indep(dirichlet::Dict{Int, T}, indep::Vector{Int}) where {T}
    colof = Dict(g => k for (k, g) in enumerate(indep))
    dir = Dict{Int, T}()
    for (g, v) in dirichlet
        haskey(colof, g) ||
            throw(ArgumentError("Dirichlet DOF $g is a mortar slave (eliminated); pin a master/independent DOF instead"))
        dir[colof[g]] = v
    end
    return dir
end

# Sparse product `A * B`, evaluated in blocks of columns of `B` if the result has
# more than `maxlen` (structural plus zero) entries. `SparseArrays` sizes its
# buffers via `size(A, 1) * size(B, 2)`, which overflows a 32-bit `Int` for
# more than about 46,000 DOFs. The default `maxlen` is 2^24 on 32-bit systems, and
# too large to matter (2^56) on 64-bit systems.
function _spmatmul(A::SparseMatrixCSC, B::SparseMatrixCSC; maxlen::Int = typemax(Int) >> 7)
    n = size(B, 2)
    blocksize = max(1, maxlen ÷ max(1, size(A, 1)))
    n <= blocksize && return A * B
    return hcat((A * B[:, j:min(j + blocksize - 1, n)] for j in 1:blocksize:n)...)
end

"""
    solve_dirichlet_mortar(dof, mesh, tq, b, dirichlet, C, indep; Krob, brob) → u_full

Assembled constrained solve. Builds `K = assemble_stiffness(...) (+ Krob)`, forms
the reduced SPD operator `Cᵀ K C`, applies the (independent-space) Dirichlet data,
and returns the lifted full solution `u_full = C·u_indep`. `C`/`indep` come from
[`build_constraints`](@ref); `C === nothing` falls back to [`solve_dirichlet`](@ref).
"""
function solve_dirichlet_mortar(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T},
                                b::AbstractVector{T}, dirichlet::Dict{Int, T},
                                C::Union{Nothing, SparseMatrixCSC{T, Int}}, indep::Vector{Int};
                                Krob::Union{Nothing, SparseMatrixCSC{T, Int}} = nothing,
                                brob::Union{Nothing, AbstractVector{T}} = nothing,
                                coef = nothing) where {D, T}
    Kfull = assemble_stiffness(dof, mesh, tq; coef = coef)
    Krob === nothing || (Kfull = Kfull + Krob)
    bfull = collect(b)
    brob === nothing || (bfull .+= brob)
    C === nothing && return solve_dirichlet(Kfull, bfull, dirichlet, dof.ndofs)

    K = _spmatmul(_spmatmul(sparse(transpose(C)), Kfull), C)
    bind = transpose(C) * bfull
    dir = _dirichlet_to_indep(dirichlet, indep)
    uind = solve_dirichlet(K, bind, dir, length(indep))
    return C * uind
end

# Matrix-free operator for `Cᵀ K C` restricted to the free independent DOFs. The
# inner `StiffnessOperator` (built with `free = Int[]`, unused) supplies the
# full-space apply `y_full = K·u_full` via `_apply_full!`; this wrapper adds the
# `C` / `Cᵀ` projection and the free-DOF restriction.
struct MortarStiffness{D, T, E}
    op    :: StiffnessOperator{D, T, E}
    C     :: SparseMatrixCSC{T, Int}
    free  :: Vector{Int}          # free positions within 1:n_indep
    xind  :: Vector{T}
    yind  :: Vector{T}
    xfull :: Vector{T}
    yfull :: Vector{T}
end

Base.size(M::MortarStiffness) = (length(M.free), length(M.free))
Base.size(M::MortarStiffness, d::Integer) = d <= 2 ? length(M.free) : 1
Base.eltype(::MortarStiffness{D, T, E}) where {D, T, E} = T

function LinearAlgebra.mul!(yf::AbstractVector, M::MortarStiffness{D, T}, xf::AbstractVector) where {D, T}
    fill!(M.xind, zero(T))
    @inbounds for (i, k) in enumerate(M.free)
        M.xind[k] = xf[i]
    end
    mul!(M.xfull, M.C, M.xind)
    _apply_full!(M.op, M.yfull, M.xfull)
    mul!(M.yind, transpose(M.C), M.yfull)
    @inbounds for (i, k) in enumerate(M.free)
        yf[i] = M.yind[k]
    end
    return yf
end

"""
    solve_dirichlet_cg_mortar(dof, mesh, tq, b, dirichlet, C, indep;
                              Krob, brob, atol, rtol, itmax, verbose, backend, coef)
        → (u_full, stats)

Matrix-free constrained solve: applies `Cᵀ K C` through the DOF map and solves the
reduced free system with Jacobi-preconditioned CG, never assembling `K`. The Jacobi
diagonal uses `diag(Cᵀ diag(K) C)` (exact off-interface; an approximation on master
DOFs — adequate as a preconditioner). `C === nothing` falls back to
[`solve_dirichlet_cg`](@ref).
"""
function solve_dirichlet_cg_mortar(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T},
                                   b::AbstractVector{T}, dirichlet::Dict{Int, T},
                                   C::Union{Nothing, SparseMatrixCSC{T, Int}}, indep::Vector{Int};
                                   Krob::Union{Nothing, SparseMatrixCSC{T, Int}} = nothing,
                                   brob::Union{Nothing, AbstractVector{T}} = nothing,
                                   atol::Real = 0.0, rtol::Real = 1.0e-10, itmax::Integer = 0,
                                   verbose::Bool = true, backend::Symbol = :dense,
                                   coef = nothing) where {D, T}
    if C === nothing
        return solve_dirichlet_cg(dof, mesh, tq, b, dirichlet; Krob = Krob, brob = brob,
                                  atol = atol, rtol = rtol, itmax = itmax, verbose = verbose,
                                  backend = backend, coef = coef)
    end
    ndofs = dof.ndofs
    n_indep = length(indep)
    colof = Dict(g => k for (k, g) in enumerate(indep))

    isdir = falses(n_indep)
    uD_ind = zeros(T, n_indep)
    for (g, v) in dirichlet
        haskey(colof, g) ||
            throw(ArgumentError("Dirichlet DOF $g is a mortar slave (eliminated); pin a master/independent DOF instead"))
        k = colof[g]
        uD_ind[k] = v
        isdir[k] = true
    end
    free = findall(!, isdir)
    (isempty(dirichlet) && Krob === nothing) &&
        throw(ArgumentError("singular system (constant null space): provide Dirichlet DOFs or a Robin term"))

    op = StiffnessOperator(dof, mesh, tq; free = Int[], Krob = Krob, backend = backend, coef = coef)
    Mop = MortarStiffness(op, C, free, zeros(T, n_indep), zeros(T, n_indep),
                          zeros(T, ndofs), zeros(T, ndofs))

    # Free-DOF RHS: (Cᵀ(b + brob) − Cᵀ K C uD)[free].
    bfull = collect(b)
    brob === nothing || (bfull .+= brob)
    bind = transpose(C) * bfull
    ufull = C * uD_ind
    yfull = Vector{T}(undef, ndofs)
    _apply_full!(op, yfull, ufull)
    AuD = transpose(C) * yfull
    b_free = bind[free] .- AuD[free]

    # Jacobi: diag(Cᵀ diag(K) C) = (C.^2)ᵀ · diag(K).
    diagK = stiffness_diagonal(op)
    d_ind = transpose(C .^ 2) * diagK
    Minv = Diagonal(one(T) ./ @view d_ind[free])

    cb = verbose ? (workspace -> false) : (workspace -> false)
    if verbose
        printstyled(stderr, "    cg(mortar): solving $(length(free)) free / $(n_indep) indep DOFs (rtol = $(T(rtol)))\n";
                    color = :light_black)
        flush(stderr)
    end
    x_free, stats = cg(Mop, b_free; M = Minv, atol = T(atol), rtol = T(rtol), itmax = Int(itmax),
                       history = false, callback = cb)
    if verbose
        printstyled(stderr, "    cg(mortar): $(stats.status) in $(stats.niter) iters\n"; color = :light_black)
        flush(stderr)
    end

    u_ind = copy(uD_ind)
    @inbounds for (i, k) in enumerate(free)
        u_ind[k] = x_free[i]
    end
    return C * u_ind, stats
end
