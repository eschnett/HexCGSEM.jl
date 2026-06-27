# Boundary handling: which global DOFs lie on tagged boundary faces (for
# Dirichlet data), and the Robin surface-integral assembly added later in this
# milestone.
#
# Face convention matches HexMeshes: face `fc ∈ 1..2D`, orthogonal reference
# axis `ax = (fc+1)÷2`, low side (`fc` odd) at local index 1 / `ξ_ax = 0`, high
# side (`fc` even) at local index `p+1` / `ξ_ax = 1`.

using HexMeshes: Mesh, element_point_and_jac
using SparseArrays: SparseMatrixCSC, sparse
using StaticArrays: SVector
using LinearAlgebra: norm, cross

"""
    boundary_dofs(dof::DofHandler{D}, mesh::Mesh{D}; tags = nothing) → Vector{Int}

Sorted global DOFs lying on geometric boundary faces (`neighbour == 0`). With
`tags` (a tuple/collection of `Int8` boundary tags) only faces whose
`mesh.conn.bdry` is in `tags` are included; `tags = nothing` takes all boundary
faces.
"""
function boundary_dofs(dof::DofHandler{D}, mesh::Mesh{D}; tags = nothing) where {D}
    n = dof.p + 1
    dims = ntuple(_ -> n, Val(D))
    lin = LinearIndices(dims)
    l2g = dof.local2global
    s = Set{Int}()
    @inbounds for e in 1:mesh.Ne, fc in 1:(2D)
        mesh.conn.neighbour[fc, e] == 0 || continue
        (tags === nothing || mesh.conn.bdry[fc, e] in tags) || continue
        ax = (fc + 1) ÷ 2
        sid = isodd(fc) ? 1 : n
        for cl in CartesianIndices(dims)
            cl[ax] == sid || continue
            push!(s, l2g[lin[cl], e])
        end
    end
    return sort!(collect(s))
end

# Surface measure |ds| at a boundary-face quadrature point, from the element
# Jacobian columns of the in-face tangent axes: a point (D=1, measure 1), an
# edge (D=2, |tangent|), or a quad (D=3, |t₁ × t₂|).
@inline _surface_measure(J, ::Tuple{}) = one(eltype(J))
@inline _surface_measure(J, t::NTuple{1, Int}) = norm(J[:, t[1]])
@inline _surface_measure(J, t::NTuple{2, Int}) = norm(cross(J[:, t[1]], J[:, t[2]]))

# Local flat indices and tangent-axis multi-indices of the nodes on face `fc`.
function _face_node_table(::Val{D}, n::Int, fc::Int) where {D}
    dims = ntuple(_ -> n, Val(D))
    lin = LinearIndices(dims)
    ax = (fc + 1) ÷ 2
    sid = isodd(fc) ? 1 : n
    taxes = ntuple(k -> (k < ax ? k : k + 1), Val(D - 1))   # the D−1 axes ≠ ax
    flats = Int[]
    tans = NTuple{D - 1, Int}[]
    for cl in CartesianIndices(dims)
        cl[ax] == sid || continue
        push!(flats, lin[cl])
        push!(tans, ntuple(k -> cl[taxes[k]], Val(D - 1)))
    end
    return ax, sid, taxes, flats, tans
end

"""
    assemble_robin(dof::DofHandler{D}, mesh::Mesh{D}, refel, qr; tags, a, g)
        → (Krob::SparseMatrixCSC, brob::Vector)

Assemble the Robin boundary contribution for the condition `a·u + ∂ₙu = g` on
faces with `bdry ∈ tags`. After integration by parts the weak form gains
`+∮ a u v` on the left (→ `Krob`) and `+∮ g v` on the right (→ `brob`):

    (K + Krob) u = b + brob .

`a(x)` and `g(x)` are functions of the physical boundary point. The surface
integral is over-integrated on the same Gauss rule `qr` (tangent directions),
with the analytic surface measure from the element Jacobian. A homogeneous
fall-off (`g = 0`) recovers a decaying solution that satisfies `∂ₙu = −a u`.
"""
function assemble_robin(dof::DofHandler{D}, mesh::Mesh{D}, refel::ReferenceElement{T},
                        qr::QuadratureRule{T}; tags, a, g) where {D, T}
    n = refel.p + 1
    Iv = qr.I
    gn = qr.nodes
    gw = qr.weights
    nq1 = qr.q + 1
    l2g = dof.local2global
    tables = ntuple(fc -> _face_node_table(Val(D), n, fc), Val(2D))
    tqdims = ntuple(_ -> nq1, Val(D - 1))

    Ii = Int[]
    Jj = Int[]
    Vv = T[]
    brob = zeros(T, dof.ndofs)

    @inbounds for e in 1:mesh.Ne, fc in 1:(2D)
        mesh.conn.neighbour[fc, e] == 0 || continue
        (tags === nothing || mesh.conn.bdry[fc, e] in tags) || continue
        ax, _, taxes, flats, tans = tables[fc]
        sξ = isodd(fc) ? zero(T) : one(T)
        nfn = length(flats)
        Vf = Vector{T}(undef, nfn)
        for cqt in CartesianIndices(tqdims)
            ξ = SVector{D, T}(ntuple(d -> (d == ax ? sξ : gn[cqt[d < ax ? d : d - 1]]), Val(D)))
            x, J = element_point_and_jac(mesh, e, ξ)
            wqf = one(T)
            for k in 1:(D - 1)
                wqf *= gw[cqt[k]]
            end
            fac = _surface_measure(J, taxes) * wqf
            ac = a(x)
            gc = g(x)
            for i in 1:nfn
                v = one(T)
                for k in 1:(D - 1)
                    v *= Iv[cqt[k], tans[i][k]]
                end
                Vf[i] = v
            end
            for i in 1:nfn
                ga = l2g[flats[i], e]
                brob[ga] += fac * gc * Vf[i]
                fa = fac * ac * Vf[i]
                for j in 1:nfn
                    push!(Ii, ga)
                    push!(Jj, l2g[flats[j], e])
                    push!(Vv, fa * Vf[j])
                end
            end
        end
    end
    return sparse(Ii, Jj, Vv, dof.ndofs, dof.ndofs), brob
end

# ---- Nonlinear (Robin-type) surface integrals for natural boundary conditions ----
#
# A nonlinear boundary condition (e.g. the XCTS apparent-horizon condition on ψ)
# contributes a surface integral `∮ g(coef, u) v dS` to the residual and
# `∮ dg(coef, u) φᵢ φⱼ dS` to the Jacobian, where `coef` is an iterate-independent
# per-quadrature-point coefficient (geometry + free data) and `u` is the current
# iterate interpolated to the face quadrature point. The geometry (surface
# measure, basis values, global DOFs, domain-outward normal, and `coef`) is
# precomputed ONCE into a `BoundaryQuadCache`; each Newton step then does only
# cheap pointwise arithmetic — the same caching split as `precompute_gauss` /
# `assemble_load_cached` for the volume term.

"""
    BoundaryQuadCache{C,T}

Precomputed per-face-quadrature-point data for nonlinear surface integrals over
tagged boundary faces. For each quadrature point on a face with `bdry ∈ tags` it
stores the global DOFs of the face nodes (`gdofs`), the face basis values there
(`Vf`), the geometric weight `fac = |ds|·w_q` (surface measure × tangential
quadrature weight), and a user coefficient `coef = coef_fn(x, n̂)` (with `n̂` the
domain-outward Euclidean unit normal). Build with [`boundary_quad_cache`](@ref);
reuse every Newton step via [`assemble_boundary_load`](@ref) /
[`assemble_boundary_reaction`](@ref).
"""
struct BoundaryQuadCache{C, T}
    ndofs :: Int
    gdofs :: Vector{Vector{Int}}
    Vf    :: Vector{Vector{T}}
    fac   :: Vector{T}
    coef  :: Vector{C}
end

"""
    boundary_quad_cache(dof, mesh, refel, qr, coef_fn; tags) → BoundaryQuadCache

Iterate the boundary faces with `bdry ∈ tags` and, at each (over-integrated) face
quadrature point, evaluate `coef_fn(x::SVector{D,T}, n̂::SVector{D,T}) -> C`, where
`x` is the physical point and `n̂` the domain-outward Euclidean unit normal (built
from the `J⁻¹` row of the face's orthogonal reference axis, signed by face side).
The surface-measure and basis tables mirror [`assemble_robin`](@ref); `coef_fn`
must be pure. Returns a [`BoundaryQuadCache`](@ref).
"""
function boundary_quad_cache(dof::DofHandler{D}, mesh::Mesh{D}, refel::ReferenceElement{T},
                             qr::QuadratureRule{T}, coef_fn; tags) where {D, T}
    n = refel.p + 1
    Iv = qr.I
    gn = qr.nodes
    gw = qr.weights
    nq1 = qr.q + 1
    l2g = dof.local2global
    tables = ntuple(fc -> _face_node_table(Val(D), n, fc), Val(2D))
    tqdims = ntuple(_ -> nq1, Val(D - 1))

    gdofs = Vector{Vector{Int}}()
    Vfs = Vector{Vector{T}}()
    facs = T[]
    coefs_any = Any[]

    @inbounds for e in 1:mesh.Ne, fc in 1:(2D)
        mesh.conn.neighbour[fc, e] == 0 || continue
        (tags === nothing || mesh.conn.bdry[fc, e] in tags) || continue
        ax, _, taxes, flats, tans = tables[fc]
        sξ = isodd(fc) ? zero(T) : one(T)
        nsign = isodd(fc) ? -one(T) : one(T)   # domain-outward sense along +ξ_ax
        nfn = length(flats)
        for cqt in CartesianIndices(tqdims)
            ξ = SVector{D, T}(ntuple(d -> (d == ax ? sξ : gn[cqt[d < ax ? d : d - 1]]), Val(D)))
            x, J = element_point_and_jac(mesh, e, ξ)
            Ji = inv(J)
            nd = nsign * SVector{D, T}(ntuple(k -> Ji[ax, k], Val(D)))   # ∝ ∇ₓ ξ_ax (outward)
            n̂ = nd / norm(nd)
            wqf = one(T)
            for k in 1:(D - 1)
                wqf *= gw[cqt[k]]
            end
            fac = _surface_measure(J, taxes) * wqf
            Vf = Vector{T}(undef, nfn)
            for i in 1:nfn
                v = one(T)
                for k in 1:(D - 1)
                    v *= Iv[cqt[k], tans[i][k]]
                end
                Vf[i] = v
            end
            gd = Int[l2g[flats[i], e] for i in 1:nfn]
            push!(gdofs, gd)
            push!(Vfs, Vf)
            push!(facs, fac)
            push!(coefs_any, coef_fn(x, n̂))
        end
    end
    coefs = identity.(coefs_any)   # narrow the element type
    C = eltype(coefs)
    return BoundaryQuadCache{C, T}(dof.ndofs, gdofs, Vfs, facs, coefs)
end

"""
    assemble_boundary_load(cache::BoundaryQuadCache, u, g) → Vector{T}

Surface load `b[i] = ∮ g(coef, u_q) φ_i dS` over the cached faces, with `u_q` the
iterate interpolated to each face quadrature point and `g(coef, u::T) -> T`. This
is the residual contribution of a nonlinear (natural / Robin) boundary condition.
"""
function assemble_boundary_load(cache::BoundaryQuadCache{C, T}, u::AbstractVector{T}, g) where {C, T}
    b = zeros(T, cache.ndofs)
    @inbounds for q in eachindex(cache.fac)
        gd = cache.gdofs[q]
        Vf = cache.Vf[q]
        uq = zero(T)
        for i in eachindex(gd)
            uq += Vf[i] * u[gd[i]]
        end
        val = cache.fac[q] * g(cache.coef[q], uq)
        for i in eachindex(gd)
            b[gd[i]] += val * Vf[i]
        end
    end
    return b
end

"""
    assemble_boundary_reaction(cache::BoundaryQuadCache, u, dg) → SparseMatrixCSC{T,Int}

Surface reaction `R[i,j] = ∮ dg(coef, u_q) φ_i φ_j dS` (the Jacobian of
[`assemble_boundary_load`](@ref) for `dg = ∂g/∂u`), assembled from the same cache.
"""
function assemble_boundary_reaction(cache::BoundaryQuadCache{C, T}, u::AbstractVector{T}, dg) where {C, T}
    Ii = Int[]
    Jj = Int[]
    Vv = T[]
    @inbounds for q in eachindex(cache.fac)
        gd = cache.gdofs[q]
        Vf = cache.Vf[q]
        uq = zero(T)
        for i in eachindex(gd)
            uq += Vf[i] * u[gd[i]]
        end
        dval = cache.fac[q] * dg(cache.coef[q], uq)
        for i in eachindex(gd)
            gi = gd[i]
            vi = Vf[i]
            for j in eachindex(gd)
                push!(Ii, gi)
                push!(Jj, gd[j])
                push!(Vv, dval * vi * Vf[j])
            end
        end
    end
    return sparse(Ii, Jj, Vv, cache.ndofs, cache.ndofs)
end
