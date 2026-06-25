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

using HexMeshes: Mesh, mortar_segments, is_conforming, element_point_and_jac
using SparseArrays: sparse, SparseMatrixCSC
using LinearAlgebra: norm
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

# Group non-conforming faces into interfaces and split each into (master, slave)
# face lists. Every mortar segment links a face to a neighbour face on the
# OPPOSITE side, so the overlap graph is bipartite: a BFS 2-colouring of each
# connected component separates the two sides (this also handles a coarse face
# split among several finer patches — one colour class is that single coarse
# face, the other is all the finer faces). The coarser side (fewer faces; ties
# broken deterministically) is the master.
function _interface_groups(mesh::Mesh{2})
    faces = Tuple{Int, Int}[]
    idx = Dict{Tuple{Int, Int}, Int}()
    for e in 1:mesh.Ne, f in 1:4
        if mesh.conn.neighbour[f, e] < 0
            idx[(f, e)] = length(faces) + 1
            push!(faces, (f, e))
        end
    end
    nf = length(faces)
    adj = [Int[] for _ in 1:nf]
    for (fe, i) in idx
        for seg in mortar_segments(mesh, fe[1], fe[2])
            nb = (Int(seg.nbr_face), Int(seg.nbr_elem))
            haskey(idx, nb) && push!(adj[i], idx[nb])
        end
    end

    color = fill(-1, nf)
    groups = Tuple{Vector{Tuple{Int, Int}}, Vector{Tuple{Int, Int}}}[]
    for start in 1:nf
        color[start] == -1 || continue
        # BFS 2-colour the component rooted at `start`.
        color[start] = 0
        queue = [start]
        comp = [start]
        head = 1
        while head <= length(queue)
            u = queue[head]
            head += 1
            for v in adj[u]
                if color[v] == -1
                    color[v] = 1 - color[u]
                    push!(queue, v)
                    push!(comp, v)
                else
                    @assert color[v] != color[u] "mortar overlap graph is not bipartite at faces $(faces[u]) / $(faces[v])"
                end
            end
        end
        side0 = [faces[i] for i in comp if color[i] == 0]
        side1 = [faces[i] for i in comp if color[i] == 1]
        master, slave = length(side0) <= length(side1) ? (side0, side1) : (side1, side0)
        push!(groups, (master, slave))
    end
    return groups
end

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

    for (mfaces, sfaces) in _interface_groups(mesh)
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
