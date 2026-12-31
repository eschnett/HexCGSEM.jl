# Non-conforming (mortar) interface coupling. The constraint operator `C`
# (`u_full = C·u_indep`) must reproduce polynomials exactly on the slave trace
# (the consistency of the L²-projection), conforming meshes must take the
# identity fast path, and the constrained solve (assembled `Cᵀ K C` Cholesky and
# matrix-free Jacobi-CG) must agree and converge. Aligned/**nested** interfaces
# (integer refinement ratio, the only kind the production excision meshes
# produce) converge spectrally on flat seams; a deliberately **coprime** 2:3
# interface (non-integer ratio) is included as a stress case — it stays
# consistent (polynomials reproduced exactly) but converges sub-optimally.

using HexCGSEM
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler,
                dof_coords, boundary_dofs, build_constraints,
                solve_dirichlet_mortar, solve_dirichlet_cg_mortar, solve_dirichlet_cg
using HexMeshes
using LinearAlgebra: norm
using SparseArrays: SparseMatrixCSC, sparse
using Test

@isdefined(_progress) ||
    (_progress(msg) = (printstyled(stderr, "  • ", msg, "\n"; color = :cyan); flush(stderr)))

# `C` reproduces constants/linears/quadratics/cubics on the slave trace to
# round-off (the projection is polynomial-consistent), and is a partition of unity.
@testset "mortar C: polynomial reproduction ($name)" for (mesh, name) in (
    (make_nonconforming_quad_mesh(Float64, 1, 2, 3), "2:3 coprime"),
    (make_nonconforming_quad_mesh(Float64, 1, 1, 2), "1:2 nested"),
    (make_split_quad_mesh(Float64, 1, 1, 2, 2, 3), "split"),
)
    @test !is_conforming(mesh)
    @testset "p=$p" for p in (2, 3, 4)
        refel = ReferenceElement(Float64, p)
        dof = DofHandler(mesh, p)
        C, indep = build_constraints(dof, mesh, refel)
        @test C !== nothing
        @test size(C) == (dof.ndofs, length(indep))
        Xg = dof_coords(dof, mesh, refel)
        for φ in (x -> 1.0, x -> 1 + 2x[1] - 3x[2], x -> x[1]^2 - x[2]^2, x -> x[1]^3 - 3x[1] * x[2]^2)
            uful = [φ(Xg[g]) for g in 1:dof.ndofs]
            @test norm(C * uful[indep] .- uful, Inf) < 1.0e-11
        end
        @test norm(C * ones(length(indep)) .- 1.0, Inf) < 1.0e-11   # partition of unity
    end
end

# A non-conforming builder at equal resolution is actually conforming: no
# coupling needed, the original fast path is preserved (`C === nothing`).
@testset "mortar: conforming mesh ⇒ identity (C === nothing)" begin
    mesh = make_nonconforming_quad_mesh(Float64, 2, 3, 3)
    @test is_conforming(mesh)
    refel = ReferenceElement(Float64, 3)
    dof = DofHandler(mesh, 3)
    C, indep = build_constraints(dof, mesh, refel)
    @test C === nothing
    @test indep == collect(1:dof.ndofs)
end

# The unconstrained matrix-free solve must refuse a non-conforming mesh rather
# than silently solving the decoupled (discontinuous) problem.
@testset "mortar: unconstrained solve rejects non-conforming mesh" begin
    mesh = make_nonconforming_quad_mesh(Float64, 1, 2, 3)
    refel = ReferenceElement(Float64, 3)
    dof = DofHandler(mesh, 3)
    tq = TensorQuadrature(refel, QuadratureRule(refel, 6), Val(2))
    @test_throws ArgumentError solve_dirichlet_cg(dof, mesh, tq, zeros(dof.ndofs),
                                                  Dict(1 => 0.0); verbose = false)
end

# Constrained solve: assembled Cholesky and matrix-free Jacobi-CG agree, and a
# harmonic solution is recovered (Δ(exp(x)sin(y)) = 0).
@testset "mortar solve: assembled == matrix-free ($name)" for (mesh, name) in (
    (make_nonconforming_quad_mesh(Float64, 1, 2, 3), "2:3 coprime"),
    (make_split_quad_mesh(Float64, 1, 1, 2, 2, 3), "split"),
)
    uex(x) = exp(x[1]) * sin(x[2])
    p = 4
    refel = ReferenceElement(Float64, p)
    dof = DofHandler(mesh, p)
    tq = TensorQuadrature(refel, QuadratureRule(refel, 2p), Val(2))
    C, indep = build_constraints(dof, mesh, refel)
    Xg = dof_coords(dof, mesh, refel)
    dv = Dict(g => uex(Xg[g]) for g in boundary_dofs(dof, mesh))
    uC = solve_dirichlet_mortar(dof, mesh, tq, zeros(dof.ndofs), dv, C, indep)
    uG, stats = solve_dirichlet_cg_mortar(dof, mesh, tq, zeros(dof.ndofs), dv, C, indep;
                                          rtol = 1.0e-12, verbose = false)
    @test stats.solved
    @test norm(uC .- uG, Inf) < 1.0e-8
    err = maximum(abs(uC[g] - uex(Xg[g])) for g in 1:dof.ndofs)
    _progress("mortar $name p=$p  Linf=$(round(err; sigdigits = 3))  chol-vs-cg=$(round(norm(uC .- uG, Inf); sigdigits = 2))")
    @test err < 1.0e-3
end

# Aligned (nested) interfaces retain spectral p-convergence.
@testset "mortar: spectral p-convergence on nested 1:2 interface" begin
    mesh = make_nonconforming_quad_mesh(Float64, 1, 1, 2)
    uex(x) = exp(x[1]) * sin(x[2])
    errs = Float64[]
    for p in (2, 3, 4, 5)
        refel = ReferenceElement(Float64, p)
        dof = DofHandler(mesh, p)
        tq = TensorQuadrature(refel, QuadratureRule(refel, 2p), Val(2))
        C, indep = build_constraints(dof, mesh, refel)
        Xg = dof_coords(dof, mesh, refel)
        dv = Dict(g => uex(Xg[g]) for g in boundary_dofs(dof, mesh))
        u = solve_dirichlet_mortar(dof, mesh, tq, zeros(dof.ndofs), dv, C, indep)
        push!(errs, maximum(abs(u[g] - uex(Xg[g])) for g in 1:dof.ndofs))
    end
    _progress("mortar nested 1:2 p-conv  Linf = $(round.(errs; sigdigits = 3))")
    @test issorted(errs; rev = true)
    @test errs[end] < errs[1] / 1.0e4        # clear spectral reduction
end

# Production binary-excision mesh: every mortar seam is NESTED (integer
# refinement ratio) for all (M, M_f), so the mortar coupling preserves accuracy —
# convergence matches the conforming two-hole mesh (set by the curved geometry,
# not the mortar). uₑₓ = sum of two logarithmic monopoles at the hole centres
# (harmonic in the domain).
@testset "mortar: two-hole disk excision mesh solves & converges" begin
    R1 = 1.0
    R2 = 100.0
    d = 10.0
    c1 = (-d / 2, 0.0)
    c2 = (d / 2, 0.0)
    uex(x) = log(hypot(x[1] - c1[1], x[2] - c1[2])) + log(hypot(x[1] - c2[1], x[2] - c2[2]))
    mesh = make_two_hole_disk_mortar_mesh(Float64, R1, R2, d, 4; M_f = 2,
                                          inner_bc = :dirichlet, outer_bc = :dirichlet)
    @test !is_conforming(mesh)
    errs = Float64[]
    for p in (2, 3, 4)
        refel = ReferenceElement(Float64, p)
        dof = DofHandler(mesh, p)
        tq = TensorQuadrature(refel, QuadratureRule(refel, 2p), Val(2))
        C, indep = build_constraints(dof, mesh, refel)
        Xg = dof_coords(dof, mesh, refel)
        dv = Dict{Int, Float64}()
        for g in boundary_dofs(dof, mesh)
            isfinite(Xg[g][1]) && (dv[g] = uex(Xg[g]))
        end
        u = solve_dirichlet_mortar(dof, mesh, tq, zeros(dof.ndofs), dv, C, indep)
        push!(errs, maximum(abs(u[g] - uex(Xg[g])) for g in 1:dof.ndofs if isfinite(Xg[g][1])))
    end
    _progress("mortar two-hole excision p-conv  Linf = $(round.(errs; sigdigits = 3))")
    @test issorted(errs; rev = true)
    @test errs[end] < 1.0e-3
end

@testset "mortar: sparse product in column blocks" begin
    # The block path is only taken on 32-bit systems by default; force it here.
    A = sparse([1, 3, 2, 5, 4, 1], [1, 1, 2, 3, 4, 4], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 5, 4)
    B = sparse([1, 2, 4, 3, 1, 4], [1, 2, 2, 5, 7, 7], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 4, 7)
    for maxlen in (1, 5, 10, 15, 34, 35)
        AB = HexCGSEM._spmatmul(A, B; maxlen)
        @test AB isa SparseMatrixCSC{Float64, Int}
        @test AB == A * B
    end
end
