# 3D non-conforming (mortar) interface coupling. The 3D constraint operator `C`
# (`u_full = C·u_indep`) generalizes the 2D one to quad-face interfaces with
# hanging EDGES: the whole slave side of each interface is assembled as one
# global surface L² system, so DOFs shared between adjacent slave faces (the
# hanging-edge nodes) are deduplicated and receive a single elimination row. It
# must (A) reproduce polynomials up to degree p across the seam to round-off,
# (B1) solve Laplace EXACTLY for harmonic-polynomial data on straight elements,
# and (B2) converge spectrally on the curved one/two-hole-ball excision meshes,
# with the assembled (`Cᵀ K C` Cholesky) and matrix-free (Jacobi-CG) backends
# agreeing. Only NESTED (integer-ratio) interfaces are supported in 3D;
# `assert_nested_mortar` rejects coprime ones.

using HexCGSEM
using HexCGSEM: ReferenceElement, QuadratureRule, TensorQuadrature, DofHandler,
                dof_coords, boundary_dofs, build_constraints,
                solve_dirichlet_mortar, solve_dirichlet_cg_mortar
using HexMeshes
using LinearAlgebra: norm
using Test

@isdefined(_progress) ||
    (_progress(msg) = (printstyled(stderr, "  • ", msg, "\n"; color = :cyan); flush(stderr)))

# monomials x^a y^b z^c with a+b+c ≤ deg
_monos3(deg) = [(a, b, c) for a in 0:deg for b in 0:(deg - a) for c in 0:(deg - a - b)]
# Dirichlet on INDEPENDENT boundary DOFs (slave boundary nodes, where the seam
# meets the box boundary in these fixtures, follow via the constraint).
function _dir_indep(uex, Xg, dof, mesh, indep)
    S = Set(indep)
    return Dict(g => uex(Xg[g]) for g in boundary_dofs(dof, mesh) if g in S)
end

# --- Gate A: polynomial reproduction across the seam (incl. hanging edges) ----
@testset "mortar3D C: polynomial reproduction ($name)" for (mesh, name) in (
    (make_nonconforming_hex_mesh(Float64, 1, 1, 2), "1:2 nested"),
    (make_split_hex_mesh(Float64, 1, 1, 2, 2), "split (central hanging edge)"),
)
    @test !is_conforming(mesh)
    assert_nested_mortar(mesh)                       # nested ⇒ no throw
    @testset "p=$p" for p in (2, 3, 4)
        refel = ReferenceElement(Float64, p)
        dof = DofHandler(mesh, p)
        C, indep = build_constraints(dof, mesh, refel)
        @test C !== nothing
        Xg = dof_coords(dof, mesh, refel)
        for (a, b, c) in _monos3(p)
            uf = Float64[x[1]^a * x[2]^b * x[3]^c for x in Xg]
            @test norm(C * uf[indep] .- uf, Inf) < 1.0e-11
        end
        @test norm(C * ones(length(indep)) .- ones(dof.ndofs), Inf) < 1.0e-11   # partition of unity
    end
end

# --- coprime interfaces are rejected in 3D ------------------------------------
@testset "mortar3D: assert_nested_mortar rejects coprime" begin
    mc = make_nonconforming_hex_mesh(Float64, 1, 2, 3)     # 2:3 coprime
    @test !is_conforming(mc)
    @test_throws ArgumentError assert_nested_mortar(mc)
    @test_throws ArgumentError build_constraints(DofHandler(mc, 3), mc, ReferenceElement(Float64, 3))
end

# --- Gate B1: exact Laplace solve on straight elements (harmonic polynomial) ---
@testset "mortar3D solve: exact on straight mesh ($name)" for (mesh, name) in (
    (make_nonconforming_hex_mesh(Float64, 1, 1, 2), "1:2 nested"),
    (make_split_hex_mesh(Float64, 1, 1, 2, 2), "split"),
)
    uex(x) = x[1]^2 - x[2]^2 + x[1] * x[2] - 2 * x[2] * x[3]    # harmonic, degree 2
    @testset "p=$p" for p in (2, 3)
        refel = ReferenceElement(Float64, p)
        dof = DofHandler(mesh, p)
        tq = TensorQuadrature(refel, QuadratureRule(refel, 2p), Val(3))
        C, indep = build_constraints(dof, mesh, refel)
        Xg = dof_coords(dof, mesh, refel)
        dir = _dir_indep(uex, Xg, dof, mesh, indep)
        uC = solve_dirichlet_mortar(dof, mesh, tq, zeros(dof.ndofs), dir, C, indep)
        uG, st = solve_dirichlet_cg_mortar(dof, mesh, tq, zeros(dof.ndofs), dir, C, indep;
                                           rtol = 1.0e-13, verbose = false)
        @test st.solved
        @test norm(uC .- uex.(Xg), Inf) < 1.0e-9          # exact solution recovered
        @test norm(uC .- uG, Inf) < 1.0e-8                # assembled == matrix-free
    end
end

# --- Gate B2: spectral convergence on curved ball excision meshes -------------
@testset "mortar3D: one-hole ball excision converges spectrally" begin
    mesh = make_one_hole_ball_mortar_mesh(Float64, 0.5, 8.0, 4; M_f = 2,
                                          inner_bc = :dirichlet, outer_bc = :dirichlet)
    @test !is_conforming(mesh)
    assert_nested_mortar(mesh)
    uex(x) = 1 / norm(x)                                  # harmonic; singularity excised
    errs = Float64[]
    for p in (2, 3, 4)
        refel = ReferenceElement(Float64, p)
        dof = DofHandler(mesh, p)
        tq = TensorQuadrature(refel, QuadratureRule(refel, 2p), Val(3))
        C, indep = build_constraints(dof, mesh, refel)
        Xg = dof_coords(dof, mesh, refel)
        dir = _dir_indep(uex, Xg, dof, mesh, indep)
        uC = solve_dirichlet_mortar(dof, mesh, tq, zeros(dof.ndofs), dir, C, indep)
        uG, st = solve_dirichlet_cg_mortar(dof, mesh, tq, zeros(dof.ndofs), dir, C, indep;
                                           rtol = 1.0e-11, verbose = false)
        @test st.solved
        @test norm(uC .- uG, Inf) < 1.0e-7                # assembled == matrix-free
        push!(errs, norm(uC .- uex.(Xg), Inf))
        _progress("one-hole p=$p ndofs=$(dof.ndofs) Linf=$(errs[end])")
    end
    @test issorted(errs; rev = true)                      # monotone p-convergence
    @test errs[end] < errs[1] / 10                        # ≥1 order over p=2→4
end

@testset "mortar3D: two-hole ball excision solves" begin
    mesh = make_two_hole_ball_mortar_mesh(Float64, 0.5, 8.0, 1.5, 4; M_f = 2,
                                          inner_bc = :dirichlet, outer_bc = :dirichlet)
    @test !is_conforming(mesh)
    assert_nested_mortar(mesh)
    c1 = (-0.75, 0.0, 0.0)
    c2 = (0.75, 0.0, 0.0)
    nrm(x, c) = sqrt((x[1] - c[1])^2 + (x[2] - c[2])^2 + (x[3] - c[3])^2)
    uex(x) = 1 / nrm(x, c1) + 1 / nrm(x, c2)
    p = 2
    refel = ReferenceElement(Float64, p)
    dof = DofHandler(mesh, p)
    tq = TensorQuadrature(refel, QuadratureRule(refel, 2p), Val(3))
    C, indep = build_constraints(dof, mesh, refel)
    Xg = dof_coords(dof, mesh, refel)
    dir = _dir_indep(uex, Xg, dof, mesh, indep)
    uC = solve_dirichlet_mortar(dof, mesh, tq, zeros(dof.ndofs), dir, C, indep)
    uG, st = solve_dirichlet_cg_mortar(dof, mesh, tq, zeros(dof.ndofs), dir, C, indep;
                                       rtol = 1.0e-11, verbose = false)
    @test st.solved
    @test norm(uC .- uG, Inf) < 1.0e-7
    @test norm(uC .- uex.(Xg), Inf) < 1.0e-1              # coarse p=2; convergence shown above
end
