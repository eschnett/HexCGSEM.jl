# Global assembly of the CG-SEM operators: scatter the per-element matrices
# (`element_matrices`) into a global `SparseMatrixCSC` through the DOF map, and
# build the Galerkin load vector for a source term.

using HexMeshes: Mesh, element_point_and_jac
using SparseArrays: SparseMatrixCSC, sparse
using StaticArrays: SMatrix
using LinearAlgebra: det, BLAS, mul!

# Threaded direct-stiffness-summation core shared by `assemble_stiffness` and
# `assemble_mass`. Each element `e` owns the disjoint contiguous COO block at
# base offset `(e-1)·nl²`, so the element loop is embarrassingly parallel: we
# split `1:Ne` into one contiguous chunk per thread, each chunk filling its own
# triplets with thread-local scratch. The per-element kernels (`element_stiffness!`
# / `element_mass!`) are BLAS-bound, so when threading we pin BLAS to a single
# thread to avoid Julia-threads × BLAS-threads oversubscription; a serial call
# (one chunk) leaves BLAS untouched so it can still use multiple threads.
# Write order is independent of the chunking, so the result is identical (and
# `sparse` sums duplicates deterministically) regardless of thread count.
function _assemble_galerkin(fill_chunk!::F, dof::DofHandler{D}, mesh::Mesh{D},
                            tq::TensorQuadrature{D, T}) where {D, T, F}
    Ne = mesh.Ne
    cap = tq.nl * tq.nl * Ne
    Ii = Vector{Int}(undef, cap)
    Jj = Vector{Int}(undef, cap)
    Vv = Vector{T}(undef, cap)
    nchunks = max(1, min(Ne, Threads.nthreads()))
    bnds = round.(Int, range(0, Ne; length = nchunks + 1))
    blas0 = BLAS.get_num_threads()
    nchunks > 1 && BLAS.set_num_threads(1)
    try
        @sync for t in 1:nchunks
            lo = bnds[t] + 1
            hi = bnds[t + 1]
            lo > hi && continue
            Threads.@spawn fill_chunk!(Ii, Jj, Vv, lo, hi)
        end
    finally
        nchunks > 1 && BLAS.set_num_threads(blas0)
    end
    return sparse(Ii, Jj, Vv, dof.ndofs, dof.ndofs)
end

"""
    assemble_stiffness(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D,T};
                       coef = nothing) → SparseMatrixCSC{T,Int}

Global stiffness, assembled by direct stiffness summation of the over-integrated
element matrices (duplicate `(i,j)` triplets are summed by `sparse`). With the
default `coef === nothing` this is the identity-coefficient Laplacian
`K[i,j] = ∫ ∇φ_i · ∇φ_j`; with a callable `coef(x) -> A::SMatrix` (symmetric) it is
the variable-coefficient operator `K[i,j] = ∫ A^{kl}(x) ∂_k φ_i ∂_l φ_j` (see
[`element_metric!`](@ref)). Symmetric; positive semidefinite (the constant vector
is its null space) before boundary conditions are applied.

The element loop is multithreaded over `Threads.nthreads()`; start Julia with
`-t N` (or `JULIA_NUM_THREADS=N`) to use it. `coef` is called once per Gauss point
inside the threaded chunks, so it must be pure and thread-safe.
"""
function assemble_stiffness(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T};
                            coef = nothing) where {D, T}
    nl = tq.nl
    nl2 = nl * nl
    l2g = dof.local2global
    return _assemble_galerkin(dof, mesh, tq) do Ii, Jj, Vv, lo, hi
        Ke, tmp, cW = stiffness_scratch(tq)
        @inbounds for e in lo:hi
            element_stiffness!(Ke, tmp, cW, mesh, e, tq, coef)
            c = (e - 1) * nl2
            for b in 1:nl
                gb = l2g[b, e]
                for a in 1:nl
                    c += 1
                    Ii[c] = l2g[a, e]
                    Jj[c] = gb
                    Vv[c] = Ke[a, b]
                end
            end
        end
    end
end

"""
    assemble_mass(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D,T})
        → SparseMatrixCSC{T,Int}

Global consistent mass `M[i,j] = ∫ φ_i φ_j` (SPD). Used for weighted-L² error
norms and for the source projection of Helmholtz-type problems.

The element loop is multithreaded over `Threads.nthreads()`; start Julia with
`-t N` (or `JULIA_NUM_THREADS=N`) to use it.
"""
function assemble_mass(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T}) where {D, T}
    nl = tq.nl
    nl2 = nl * nl
    l2g = dof.local2global
    return _assemble_galerkin(dof, mesh, tq) do Ii, Jj, Vv, lo, hi
        Me, tmp, md = mass_scratch(tq)
        @inbounds for e in lo:hi
            element_mass!(Me, tmp, md, mesh, e, tq)
            c = (e - 1) * nl2
            for b in 1:nl
                gb = l2g[b, e]
                for a in 1:nl
                    c += 1
                    Ii[c] = l2g[a, e]
                    Jj[c] = gb
                    Vv[c] = Me[a, b]
                end
            end
        end
    end
end

"""
    assemble_load(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D,T}, f)
        → Vector{T}

Galerkin load `b[i] = ∫ f φ_i`, with `f(x::SVector{D})` evaluated at the (rich)
Gauss points and integrated with the element measure `|det J|`.
"""
function assemble_load(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T}, f) where {D, T}
    nl = tq.nl
    rhs = zeros(T, dof.ndofs)
    l2g = dof.local2global
    le = Vector{T}(undef, nl)
    @inbounds for e in 1:mesh.Ne
        fill!(le, zero(T))
        for qf in 1:tq.nq
            x, J = element_point_and_jac(mesh, e, tq.ξ[qf])
            fac = tq.wref[qf] * abs(det(J)) * f(x)
            for a in 1:nl
                le[a] += fac * tq.V[qf, a]
            end
        end
        for a in 1:nl
            rhs[l2g[a, e]] += le[a]
        end
    end
    return rhs
end

"""
    assemble_reaction(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D,T}, c)
        → SparseMatrixCSC{T,Int}

Global reaction (variable-coefficient mass) matrix `R[i,j] = ∫ c(x) φ_i φ_j`, for
the callable `c(x::SVector{D,T}) -> T`. Symmetric. Used as the zeroth-order
(Jacobian) term of the nonlinear elliptic problem: `c(x) = ∂s/∂ψ` evaluated at the
current iterate. Assembled by the same threaded direct stiffness summation as
[`assemble_mass`](@ref); `c` is called once per Gauss point inside the threaded
chunks, so it must be pure and thread-safe.
"""
function assemble_reaction(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T},
                           c) where {D, T}
    nl = tq.nl
    nl2 = nl * nl
    l2g = dof.local2global
    return _assemble_galerkin(dof, mesh, tq) do Ii, Jj, Vv, lo, hi
        Re, tmp, rd = reaction_scratch(tq)
        @inbounds for e in lo:hi
            element_reaction!(Re, tmp, rd, mesh, e, tq, c)
            cc = (e - 1) * nl2
            for b in 1:nl
                gb = l2g[b, e]
                for a in 1:nl
                    cc += 1
                    Ii[cc] = l2g[a, e]
                    Jj[cc] = gb
                    Vv[cc] = Re[a, b]
                end
            end
        end
    end
end

"""
    gauss_weights(mesh::Mesh{D}, tq::TensorQuadrature{D,T}) → Matrix{T}   (nq × Ne)

Precompute the geometric quadrature weight `w[qf,e] = w_q · |det J(ξ_q)|` at every
Gauss point of every element. This is iterate-independent, so caching it lets the
cached nonlinear assemblers ([`assemble_load_cached`](@ref),
[`assemble_reaction_cached`](@ref)) avoid recomputing the element Jacobian on every
Newton step. Threaded; writes are to disjoint columns, so the result is
thread-count independent.
"""
function gauss_weights(mesh::Mesh{D}, tq::TensorQuadrature{D, T}) where {D, T}
    w = Matrix{T}(undef, tq.nq, mesh.Ne)
    Threads.@threads for e in 1:mesh.Ne
        @inbounds for qf in 1:tq.nq
            _, J = element_point_and_jac(mesh, e, tq.ξ[qf])
            w[qf, e] = tq.wref[qf] * abs(det(J))
        end
    end
    return w
end

"""
    gauss_jacobian_inv(mesh::Mesh{D}, tq::TensorQuadrature{D,T}) → Matrix{SMatrix{D,D,T}}

The inverse element Jacobian `J⁻¹` at every Gauss point (`nq × Ne`), precomputed
once (threaded; disjoint columns ⇒ thread-count independent). Pairs with
[`gauss_weights`](@ref): with `J = ∂x/∂ξ`, a physical gradient is
`∂_{x_k} u = Σ_d (J⁻¹)_{dk} ∂_{ξ_d} u` (i.e. `∇ₓu = transpose(J⁻¹)·∇_ξ u`), so the
cached `J⁻¹` lets a nonlinear/coupled assembler form physical gradients each Newton
step without recomputing the element map.
"""
function gauss_jacobian_inv(mesh::Mesh{D}, tq::TensorQuadrature{D, T}) where {D, T}
    Ji = Matrix{SMatrix{D, D, T, D * D}}(undef, tq.nq, mesh.Ne)
    Threads.@threads for e in 1:mesh.Ne
        @inbounds for qf in 1:tq.nq
            _, J = element_point_and_jac(mesh, e, tq.ξ[qf])
            Ji[qf, e] = inv(J)
        end
    end
    return Ji
end

"""
    precompute_gauss(mesh::Mesh{D}, tq::TensorQuadrature{D,T}, g) → Matrix   (nq × Ne)

Evaluate `g(x::SVector{D,T})` at every Gauss point once (threaded), returning
`P[qf,e] = g(x_{qf,e})`. Use to cache an EXPENSIVE, iterate-independent coefficient
field (e.g. the XCTS free data) so each Newton step does only cheap pointwise
arithmetic on the stored values. Element type is inferred from `g`.
"""
function precompute_gauss(mesh::Mesh{D}, tq::TensorQuadrature{D, T}, g) where {D, T}
    x1, _ = element_point_and_jac(mesh, 1, tq.ξ[1])
    C = typeof(g(x1))
    P = Matrix{C}(undef, tq.nq, mesh.Ne)
    Threads.@threads for e in 1:mesh.Ne
        @inbounds for qf in 1:tq.nq
            x, _ = element_point_and_jac(mesh, e, tq.ξ[qf])
            P[qf, e] = g(x)
        end
    end
    return P
end

"""
    assemble_load_cached(dof, mesh, tq, w, u, P, f) → Vector{T}

Cached form of [`assemble_nonlinear_load`](@ref): `b[i] = ∫ f(P[qf,e], u(x_q)) φ_i`,
using precomputed geometric weights `w` ([`gauss_weights`](@ref)) and precomputed
per-Gauss coefficient `P` ([`precompute_gauss`](@ref)). `f(p, u::T) -> T` is cheap
pointwise arithmetic; no free-data or Jacobian is recomputed. `u(x_q)` is the
current iterate interpolated to the Gauss points.
"""
function assemble_load_cached(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T},
                              w::AbstractMatrix{T}, u::AbstractVector{T}, P::AbstractMatrix, f) where {D, T}
    nl = tq.nl
    rhs = zeros(T, dof.ndofs)
    l2g = dof.local2global
    ul = Vector{T}(undef, nl)
    le = Vector{T}(undef, nl)
    @inbounds for e in 1:mesh.Ne
        for a in 1:nl
            ul[a] = u[l2g[a, e]]
        end
        fill!(le, zero(T))
        for qf in 1:tq.nq
            uq = zero(T)
            for a in 1:nl
                uq += tq.V[qf, a] * ul[a]
            end
            fac = w[qf, e] * f(P[qf, e], uq)
            for a in 1:nl
                le[a] += fac * tq.V[qf, a]
            end
        end
        for a in 1:nl
            rhs[l2g[a, e]] += le[a]
        end
    end
    return rhs
end

"""
    assemble_reaction_cached(dof, mesh, tq, w, u, P, c) → SparseMatrixCSC{T,Int}

Cached form of [`assemble_nonlinear_reaction`](@ref): `R[i,j] = ∫ c(P[qf,e], u(x_q)) φ_i φ_j`,
with precomputed weights `w` and coefficient `P` (see [`assemble_load_cached`](@ref)).
`c(p, u::T) -> T`. Threaded direct stiffness summation.
"""
function assemble_reaction_cached(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T},
                                  w::AbstractMatrix{T}, u::AbstractVector{T}, P::AbstractMatrix, c) where {D, T}
    nl = tq.nl
    nl2 = nl * nl
    l2g = dof.local2global
    return _assemble_galerkin(dof, mesh, tq) do Ii, Jj, Vv, lo, hi
        Re, tmp, rd = reaction_scratch(tq)
        ul = Vector{T}(undef, nl)
        @inbounds for e in lo:hi
            for a in 1:nl
                ul[a] = u[l2g[a, e]]
            end
            for qf in 1:tq.nq
                uq = zero(T)
                for a in 1:nl
                    uq += tq.V[qf, a] * ul[a]
                end
                rd[qf] = w[qf, e] * c(P[qf, e], uq)
            end
            fill!(Re, zero(T))
            tmp .= rd .* tq.V
            mul!(Re, transpose(tq.V), tmp, one(T), one(T))
            cc = (e - 1) * nl2
            for b in 1:nl
                gb = l2g[b, e]
                for a in 1:nl
                    cc += 1
                    Ii[cc] = l2g[a, e]
                    Jj[cc] = gb
                    Vv[cc] = Re[a, b]
                end
            end
        end
    end
end

"""
    assemble_nonlinear_reaction(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D,T},
                                u::AbstractVector{T}, c) → SparseMatrixCSC{T,Int}

Reaction matrix `R[i,j] = ∫ c(x, u(x)) φ_i φ_j` whose coefficient depends on the
current iterate `u(x_q) = Σ_a V[q,a] u_local[a]` evaluated at the Gauss points.
`c(x::SVector{D,T}, u::T) -> T`. This is the Newton Jacobian's zeroth-order term
for a pointwise nonlinearity: `c = ∂s/∂u`. Assembled by the same threaded direct
stiffness summation as [`assemble_reaction`](@ref); `c` must be pure and
thread-safe.
"""
function assemble_nonlinear_reaction(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T},
                                     u::AbstractVector{T}, c) where {D, T}
    nl = tq.nl
    nl2 = nl * nl
    l2g = dof.local2global
    return _assemble_galerkin(dof, mesh, tq) do Ii, Jj, Vv, lo, hi
        Re, tmp, rd = reaction_scratch(tq)
        ul = Vector{T}(undef, nl)
        @inbounds for e in lo:hi
            for a in 1:nl
                ul[a] = u[l2g[a, e]]
            end
            for qf in 1:tq.nq
                x, J = element_point_and_jac(mesh, e, tq.ξ[qf])
                uq = zero(T)
                for a in 1:nl
                    uq += tq.V[qf, a] * ul[a]
                end
                rd[qf] = tq.wref[qf] * abs(det(J)) * c(x, uq)
            end
            fill!(Re, zero(T))
            tmp .= rd .* tq.V
            mul!(Re, transpose(tq.V), tmp, one(T), one(T))
            cc = (e - 1) * nl2
            for b in 1:nl
                gb = l2g[b, e]
                for a in 1:nl
                    cc += 1
                    Ii[cc] = l2g[a, e]
                    Jj[cc] = gb
                    Vv[cc] = Re[a, b]
                end
            end
        end
    end
end

"""
    assemble_nonlinear_load(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D,T},
                            u::AbstractVector{T}, s) → Vector{T}

Galerkin load `b[i] = ∫ s(x, u(x)) φ_i` of a pointwise source `s` evaluated at the
(rich) Gauss points, where `u(x_q) = Σ_a V[q,a] u_local[a]` is the current iterate
interpolated to the quadrature points. `s(x::SVector{D,T}, u::T) -> T`. This is the
reaction part of the nonlinear residual; the stiffness part is the
(variable-coefficient) operator applied to `u`. Serial (O(nq·Ne), negligible next
to assembly/factorization).
"""
function assemble_nonlinear_load(dof::DofHandler{D}, mesh::Mesh{D}, tq::TensorQuadrature{D, T},
                                 u::AbstractVector{T}, s) where {D, T}
    nl = tq.nl
    rhs = zeros(T, dof.ndofs)
    l2g = dof.local2global
    ul = Vector{T}(undef, nl)
    le = Vector{T}(undef, nl)
    @inbounds for e in 1:mesh.Ne
        for a in 1:nl
            ul[a] = u[l2g[a, e]]
        end
        fill!(le, zero(T))
        for qf in 1:tq.nq
            x, J = element_point_and_jac(mesh, e, tq.ξ[qf])
            uq = zero(T)
            for a in 1:nl
                uq += tq.V[qf, a] * ul[a]
            end
            fac = tq.wref[qf] * abs(det(J)) * s(x, uq)
            for a in 1:nl
                le[a] += fac * tq.V[qf, a]
            end
        end
        for a in 1:nl
            rhs[l2g[a, e]] += le[a]
        end
    end
    return rhs
end
