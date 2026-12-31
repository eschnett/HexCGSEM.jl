# Non-conforming (mortar) interface coupling for CG-SEM.
#
# A HexMeshes non-conforming face (`conn.neighbour < 0`) abuts several
# differently-sized neighbour faces; the two sides' GLL nodes do not coincide,
# so the direct-stiffness gather in `dofmap.jl` leaves the discrete space
# DISCONTINUOUS across the seam. This module restores a conforming H¹ subspace
# by the (projected) **mortar method**: per interface one side is the *master*
# (its interface DOFs stay independent) and the other is the *slave* (its
# interface DOFs are eliminated by an L²-projection onto the master trace).
#
# The result is a sparse constraint operator `C :: (ndofs × n_indep)` with
# `u_full = C · u_indep`: identity on independent DOFs, and a projection row on
# each eliminated slave DOF. Applying the global operator as the Galerkin product
# `Cᵀ K C` keeps it symmetric positive (semi)definite, so the existing
# Cholesky / Jacobi-CG stack is reused unchanged. Conforming meshes return
# `(nothing, ndofs)` and take the original fast path.
#
# Scope: 2D (interface = 1D edge). 3D faces / hanging edges are a follow-on; the
# per-segment quadrature generalises, but the 3D hanging-EDGE cross-points need
# extra unification not handled here.
#
# Mortar geometry comes from `mortar_segments(mesh, f, e)`: each `MortarSegment`
# gives the self-side and neighbour-side overlap intervals as exact rationals in
# the respective face-local `[0,1]` tangent coordinate, plus an `orientation`
# (0 = identity / increasing, 1 = flip) relating them.

using HexMeshes: Mesh, mortar_segments, is_conforming, element_point_and_jac,
    mortar_interface_groups, mortar_orientation_axes, assert_nested_mortar
using SparseArrays: sparse, SparseMatrixCSC
using LinearAlgebra: norm, cross
using StaticArrays: SVector

# Barycentric-Lagrange values ℓ_1..ℓ_n of the degree-p GLL nodal basis at
# `x ∈ [0,1]` (nodes `refel.nodes`, weights `refel.baryweights`).
function _lagrange_row(nodes::AbstractVector{T}, bw::AbstractVector{T}, x::T) where {T}
    n = length(nodes)
    ℓ = zeros(T, n)
    @inbounds for j in 1:n
        if x == nodes[j]
            ℓ[j] = one(T)
            return ℓ
        end
    end
    s = zero(T)
    @inbounds for j in 1:n
        t = bw[j] / (x - nodes[j])
        ℓ[j] = t
        s += t
    end
    @inbounds for j in 1:n
        ℓ[j] /= s
    end
    return ℓ
end

# Global DOF at each tangent-node index `1..n` of face `fc` of element `e`
# (2D: `n = p+1` nodes along the single in-face tangent axis).
function _face_tan_dofs(dof::DofHandler{2}, fc::Int, e::Int, n::Int)
    _, _, _, flats, tans = _face_node_table(Val(2), n, fc)
    g = Vector{Int}(undef, n)
    @inbounds for k in eachindex(flats)
        g[tans[k][1]] = dof.local2global[flats[k], e]
    end
    return g
end

# Global DOF at each tangent-node index `(i,j) ∈ 1..n × 1..n` of face `fc` of
# element `e`, indexed by the two in-face tangent axes (3D: `n = p+1` nodes per
# axis, axes in ascending order as in `_face_node_table`).
function _face_tan_dofs(dof::DofHandler{3}, fc::Int, e::Int, n::Int)
    _, _, _, flats, tans = _face_node_table(Val(3), n, fc)
    g = Matrix{Int}(undef, n, n)
    @inbounds for k in eachindex(flats)
        g[tans[k][1], tans[k][2]] = dof.local2global[flats[k], e]
    end
    return g
end

# The master/slave bipartition of each non-conforming interface is pure mesh
# topology and now lives in HexMeshes as `mortar_interface_groups(mesh)` (BFS
# 2-colouring of the mortar overlap graph; coarser side = master). Reused here
# for both the 2D and 3D constraint builders.

"""
    build_constraints(dof::DofHandler{2}, mesh::Mesh{2}, refel::ReferenceElement{T};
                      qdeg = 2refel.p) → (C, indep)

Build the mortar constraint operator for a 2D non-conforming `mesh`. Returns
`(C::SparseMatrixCSC{T}, indep::Vector{Int})` with `u_full = C · u_indep`, where
`indep[k]` is the global DOF carried by column `k` (so `n_indep = length(indep)`).
For a conforming mesh returns `(nothing, collect(1:dof.ndofs))` — `C === nothing`
signals the identity (original fast path).

Per interface the slave-side interface DOFs (except the two shared cross-point
endpoints) are eliminated by `u_B = M_ss⁻¹ M_sm · u_master`, where `M_ss`,
`M_sm` are the slave-side and slave×master interface mass matrices integrated
segment-by-segment with a degree-`qdeg` Gauss rule and the slave-side arclength.
"""
function build_constraints(dof::DofHandler{2}, mesh::Mesh{2}, refel::ReferenceElement{T};
                           qdeg::Int = 2 * refel.p) where {T}
    is_conforming(mesh) && return (nothing, collect(1:dof.ndofs))
    n = refel.p + 1
    nodes = refel.nodes
    bw = refel.baryweights
    qr = QuadratureRule(refel, qdeg)
    gξ = qr.nodes
    gw = qr.weights

    elim = Dict{Int, Dict{Int, T}}()        # eliminated slave dof → (master dof → coeff)

    for (mfaces, sfaces) in mortar_interface_groups(mesh)
        mset = unique(reduce(vcat, (_face_tan_dofs(dof, f, e, n) for (f, e) in mfaces)))
        sset = unique(reduce(vcat, (_face_tan_dofs(dof, f, e, n) for (f, e) in sfaces)))
        mloc = Dict(g => k for (k, g) in enumerate(mset))
        sloc = Dict(g => k for (k, g) in enumerate(sset))
        NA = length(mset)
        NB = length(sset)
        MBB = zeros(T, NB, NB)
        MBA = zeros(T, NB, NA)

        for (fs, es) in sfaces
            gs = _face_tan_dofs(dof, fs, es, n)
            axs = (fs + 1) ÷ 2
            sξs = isodd(fs) ? zero(T) : one(T)
            taxs = axs == 1 ? 2 : 1
            for seg in mortar_segments(mesh, fs, es)
                a0 = T(seg.a_lo[1]) / T(seg.den_a[1])
                a1 = T(seg.a_hi[1]) / T(seg.den_a[1])
                b0 = T(seg.b_lo[1]) / T(seg.den_b[1])
                b1 = T(seg.b_hi[1]) / T(seg.den_b[1])
                em = Int(seg.nbr_elem)
                fm = Int(seg.nbr_face)
                flip = Int(seg.orientation) != 0
                gm = _face_tan_dofs(dof, fm, em, n)
                for q in eachindex(gξ)
                    λ = gξ[q]
                    ts = a0 + λ * (a1 - a0)
                    tm = flip ? b1 - λ * (b1 - b0) : b0 + λ * (b1 - b0)
                    ξ = SVector{2, T}(ntuple(d -> d == axs ? sξs : ts, Val(2)))
                    _, J = element_point_and_jac(mesh, es, ξ)
                    meas = norm(J[:, taxs])
                    w = gw[q] * (a1 - a0) * meas
                    ℓs = _lagrange_row(nodes, bw, ts)
                    ℓm = _lagrange_row(nodes, bw, tm)
                    for i in 1:n
                        bi = sloc[gs[i]]
                        wi = w * ℓs[i]
                        for j in 1:n
                            MBB[bi, sloc[gs[j]]] += wi * ℓs[j]
                        end
                        for k in 1:n
                            MBA[bi, mloc[gm[k]]] += wi * ℓm[k]
                        end
                    end
                end
            end
        end

        # Cross-points are slave nodes that coincide with a master node (a shared
        # deduplicated global DOF): the two interface endpoints always, plus any
        # aligned interior corners. Keep them independent (continuity is automatic
        # at a shared DOF) and solve only for the remaining interior slave DOFs.
        shared = [g for g in sset if haskey(mloc, g)]
        @assert length(shared) >= 2 "expected ≥2 mortar cross-points, got $(length(shared))"
        sharedloc = [sloc[g] for g in shared]
        intloc = setdiff(1:NB, sharedloc)
        isempty(intloc) && continue                            # fully aligned ⇒ nothing to eliminate

        RHS = MBA[intloc, :]                                   # NB_int × NA
        for (cloc, g) in zip(sharedloc, shared)
            RHS[:, mloc[g]] .-= MBB[intloc, cloc]              # move M_ss·u_shared to RHS
        end
        Pint = MBB[intloc, intloc] \ RHS                       # NB_int × NA

        for (r, li) in enumerate(intloc)
            g = sset[li]
            row = Dict{Int, T}()
            for kA in 1:NA
                c = Pint[r, kA]
                c == 0 || (row[mset[kA]] = get(row, mset[kA], zero(T)) + c)
            end
            elim[g] = row
        end
    end

    return _assemble_constraint_matrix(T, dof.ndofs, elim)
end

"""
    build_constraints(dof::DofHandler{3}, mesh::Mesh{3}, refel::ReferenceElement{T};
                      qdeg = 2refel.p) → (C, indep)

Build the mortar constraint operator for a 3D non-conforming `mesh` (interface =
2D quad face). Returns `(C::SparseMatrixCSC{T}, indep::Vector{Int})` with
`u_full = C · u_indep`; a conforming mesh returns `(nothing, collect(1:ndofs))`.

The algorithm is the direct generalization of the 2D method: per interface group
(`mortar_interface_groups`, coarser side = master) the entire slave side is
assembled as ONE global surface L² system — slave×slave mass `M_ss` and
slave×master mixed mass `M_sm`, integrated face-by-face / segment-by-segment with
a degree-`qdeg` tensor Gauss rule and the surface measure `|∂x/∂ξ_{t₁}×∂x/∂ξ_{t₂}|`.
DOFs shared between adjacent slave faces (hanging-edge / interior fine edges) are
deduplicated into a single column of the global `M_ss` (their mass contributions
ADD), so each hanging slave DOF receives exactly ONE elimination row — this is the
3D hanging-edge unification, obtained for free from the global per-interface
assembly (no per-face conflict). Slave DOFs that coincide with a master DOF
(shared mesh vertices/edges, e.g. interface corners) stay independent; the
remaining interior slave DOFs are eliminated by
`u_B = M_ss⁻¹ (M_sm · u_master − M_ss[:,shared] · u_shared)`.

Requires **nested integer refinement** at every interface (`assert_nested_mortar`);
coprime jumps are rejected because the projection is then not polynomial-exact.
"""
function build_constraints(dof::DofHandler{3}, mesh::Mesh{3}, refel::ReferenceElement{T};
                           qdeg::Int = 2 * refel.p) where {T}
    is_conforming(mesh) && return (nothing, collect(1:dof.ndofs))
    assert_nested_mortar(mesh)
    n = refel.p + 1
    nodes = refel.nodes
    bw = refel.baryweights
    qr = QuadratureRule(refel, qdeg)
    gξ = qr.nodes
    gw = qr.weights
    nq = length(gξ)

    elim = Dict{Int, Dict{Int, T}}()        # eliminated slave dof → (master dof → coeff)

    for (mfaces, sfaces) in mortar_interface_groups(mesh)
        mset = unique(reduce(vcat, (vec(_face_tan_dofs(dof, f, e, n)) for (f, e) in mfaces)))
        sset = unique(reduce(vcat, (vec(_face_tan_dofs(dof, f, e, n)) for (f, e) in sfaces)))
        mloc = Dict(g => k for (k, g) in enumerate(mset))
        sloc = Dict(g => k for (k, g) in enumerate(sset))
        NA = length(mset)
        NB = length(sset)
        MBB = zeros(T, NB, NB)
        MBA = zeros(T, NB, NA)

        for (fs, es) in sfaces
            gs = _face_tan_dofs(dof, fs, es, n)              # slave face DOFs g[i,j]
            axs = (fs + 1) ÷ 2
            sξs = isodd(fs) ? zero(T) : one(T)
            taxs = (axs == 1 ? 2 : 1, axs == 3 ? 2 : 3)      # in-face tangent axes (ascending)
            for seg in mortar_segments(mesh, fs, es)
                a0 = ntuple(t -> T(seg.a_lo[t]) / T(seg.den_a[t]), Val(2))
                a1 = ntuple(t -> T(seg.a_hi[t]) / T(seg.den_a[t]), Val(2))
                b0 = ntuple(t -> T(seg.b_lo[t]) / T(seg.den_b[t]), Val(2))
                b1 = ntuple(t -> T(seg.b_hi[t]) / T(seg.den_b[t]), Val(2))
                em = Int(seg.nbr_elem)
                fm = Int(seg.nbr_face)
                perm, flip = mortar_orientation_axes(Int(seg.orientation), Val(2))
                gm = _face_tan_dofs(dof, fm, em, n)          # master face DOFs g[k,l]
                for q2 in 1:nq, q1 in 1:nq
                    λ = (gξ[q1], gξ[q2])
                    ts = ntuple(t -> a0[t] + λ[t] * (a1[t] - a0[t]), Val(2))
                    # master coord along the B-axis `perm[t]` that A-axis `t` maps to;
                    # then reorder into the master face's own (1,2) tangent-axis order.
                    mc = ntuple(t -> (s = flip[t] ? (one(T) - λ[t]) : λ[t];
                                      b0[perm[t]] + s * (b1[perm[t]] - b0[perm[t]])), Val(2))
                    tm1 = perm[1] == 1 ? mc[1] : mc[2]
                    tm2 = perm[1] == 1 ? mc[2] : mc[1]
                    ξ = SVector{3, T}(ntuple(d -> d == axs ? sξs :
                                             (d == taxs[1] ? ts[1] : ts[2]), Val(3)))
                    _, J = element_point_and_jac(mesh, es, ξ)
                    meas = _surface_measure(J, taxs)
                    w = gw[q1] * gw[q2] * (a1[1] - a0[1]) * (a1[2] - a0[2]) * meas
                    ℓs1 = _lagrange_row(nodes, bw, ts[1])
                    ℓs2 = _lagrange_row(nodes, bw, ts[2])
                    ℓm1 = _lagrange_row(nodes, bw, tm1)
                    ℓm2 = _lagrange_row(nodes, bw, tm2)
                    for i2 in 1:n, i1 in 1:n
                        bi = sloc[gs[i1, i2]]
                        wi = w * ℓs1[i1] * ℓs2[i2]
                        wi == 0 && continue
                        for j2 in 1:n, j1 in 1:n
                            MBB[bi, sloc[gs[j1, j2]]] += wi * ℓs1[j1] * ℓs2[j2]
                        end
                        for k2 in 1:n, k1 in 1:n
                            MBA[bi, mloc[gm[k1, k2]]] += wi * ℓm1[k1] * ℓm2[k2]
                        end
                    end
                end
            end
        end

        # Slave nodes that coincide with a master node (shared deduplicated global
        # DOF: interface corners always, plus aligned edge/face nodes) stay
        # independent — continuity is automatic at a shared DOF.
        shared = [g for g in sset if haskey(mloc, g)]
        sharedloc = [sloc[g] for g in shared]
        intloc = setdiff(1:NB, sharedloc)
        isempty(intloc) && continue                            # fully aligned ⇒ nothing to eliminate

        RHS = MBA[intloc, :]                                   # NB_int × NA
        for (cloc, g) in zip(sharedloc, shared)
            RHS[:, mloc[g]] .-= MBB[intloc, cloc]              # move M_ss·u_shared to RHS
        end
        Pint = MBB[intloc, intloc] \ RHS                       # NB_int × NA

        for (r, li) in enumerate(intloc)
            g = sset[li]
            row = Dict{Int, T}()
            for kA in 1:NA
                c = Pint[r, kA]
                c == 0 || (row[mset[kA]] = get(row, mset[kA], zero(T)) + c)
            end
            elim[g] = row
        end
    end

    return _assemble_constraint_matrix(T, dof.ndofs, elim)
end

# Assemble the sparse `(ndofs × n_indep)` constraint matrix from the per-DOF
# elimination rows: identity column for each independent DOF, projection entries
# for each eliminated slave DOF. Returns `(C, indep)` with `indep[k]` the global
# DOF carried by column `k`.
function _assemble_constraint_matrix(::Type{T}, ndofs::Int, elim::Dict{Int, Dict{Int, T}}) where {T}
    iselim = falses(ndofs)
    for g in keys(elim)
        iselim[g] = true
    end
    indep = [g for g in 1:ndofs if !iselim[g]]
    col = Dict(g => k for (k, g) in enumerate(indep))

    Ii = Int[]
    Jj = Int[]
    Vv = T[]
    for g in indep
        push!(Ii, g)
        push!(Jj, col[g])
        push!(Vv, one(T))
    end
    for (g, row) in elim
        for (gm, c) in row
            @assert haskey(col, gm) "mortar master DOF $gm is itself eliminated (chained interfaces unsupported)"
            push!(Ii, g)
            push!(Jj, col[gm])
            push!(Vv, c)
        end
    end
    return (sparse(Ii, Jj, Vv, ndofs, length(indep)), indep)
end
