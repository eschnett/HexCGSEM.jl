# Per-element spectral-decay indicator (hp-adaptivity ingredient). Checks the two
# signals against fields of known regularity: the truncation proxy must be ~0 for
# exactly-representable polynomials, must fall spectrally as p rises for smooth
# fields, and must be large for under-resolved oscillatory fields; the decay rate
# σ must separate smooth-but-under-resolved (σ > 0 → p-refine) from rough
# (σ ≤ 0 → h-refine).

using HexCGSEM
using HexCGSEM: ReferenceElement, DofHandler, ModalDecay, spectral_indicator,
                element_modal_coeffs, dof_coords, ndofs
using HexMeshes: make_uniform_hex_mesh
using Test

@isdefined(_progress) ||
    (_progress(msg) = (printstyled(stderr, "  • ", msg, "\n"; color = :cyan); flush(stderr)))

_evalf(f, dof, mesh, refel) = [f(p[1], p[2], p[3]) for p in dof_coords(dof, mesh, refel)]

@testset "spectral indicator (T=$T)" for T in (Float64,)
    mesh = make_uniform_hex_mesh(T, 2, T(0), T(1))     # 2×2×2 on [0,1]³

    @testset "modal round-trip (nodal→modal→nodal)" begin
        # element_modal_coeffs is the forward transform; the modal→nodal Vandermonde
        # must invert it. Verify on a random element field.
        p = 4
        refel = ReferenceElement(T, p)
        md = ModalDecay(refel)
        n = p + 1
        ul = randn(T, n^3)
        a = element_modal_coeffs(md, ul, Val(3))
        @test size(a) == (n, n, n)
        # invert per axis with the (forward) Vandermonde V = inv(Vinv)
        V = inv(md.Vinv)
        b = a
        for d in 1:3
            b = HexCGSEM._mode_apply(V, b, d)
        end
        @test maximum(abs, vec(b) .- ul) < 1e-10
    end

    @testset "exact polynomial ⇒ proxy ≈ 0 (p=$p)" for p in (3, 5, 7)
        refel = ReferenceElement(T, p)
        dof = DofHandler(mesh, p)
        md = ModalDecay(refel)
        _progress("proxy on exact degree-2 polynomial, p=$p")
        ug = _evalf((x, y, z) -> x^2 + y^2 - T(0.3) * z^2, dof, mesh, refel)
        r = spectral_indicator(md, dof, ug)
        @test length(r.proxy) == mesh.Ne
        @test length(r.sigma) == mesh.Ne
        @test maximum(r.proxy) < 1e-20            # degree-2 exactly represented for p≥2
    end

    @testset "smooth field ⇒ proxy decays spectrally in p" begin
        f = (x, y, z) -> sin(2x) * cos(T(1.3) * y)
        proxies = T[]
        for p in (3, 5, 7)
            refel = ReferenceElement(T, p)
            dof = DofHandler(mesh, p)
            md = ModalDecay(refel)
            push!(proxies, maximum(spectral_indicator(md, dof, _evalf(f, dof, mesh, refel)).proxy))
        end
        _progress("smooth proxy vs p: $(proxies)")
        @test proxies[2] < proxies[1] / 10        # spectral (fast) decay
        @test proxies[3] < proxies[2] / 10
    end

    @testset "under-resolved oscillatory ⇒ large proxy, falls with p" begin
        f = (x, y, z) -> sin(19x)
        p3 = let p = 3
            refel = ReferenceElement(T, p); dof = DofHandler(mesh, p); md = ModalDecay(refel)
            maximum(spectral_indicator(md, dof, _evalf(f, dof, mesh, refel)).proxy)
        end
        p7 = let p = 7
            refel = ReferenceElement(T, p); dof = DofHandler(mesh, p); md = ModalDecay(refel)
            maximum(spectral_indicator(md, dof, _evalf(f, dof, mesh, refel)).proxy)
        end
        @test p3 > 1e-3                            # clearly flagged as under-resolved
        @test p7 < p3                              # resolves as p rises
    end

    @testset "σ separates smooth-underresolved (→p) from rough (→h)" begin
        p = 3
        refel = ReferenceElement(T, p)
        dof = DofHandler(mesh, p)
        md = ModalDecay(refel)
        σ_smooth = minimum(spectral_indicator(md, dof, _evalf((x, y, z) -> sin(7x), dof, mesh, refel)).sigma)
        σ_rough  = minimum(spectral_indicator(md, dof, _evalf((x, y, z) -> sin(19x), dof, mesh, refel)).sigma)
        _progress("σ_smooth=$(σ_smooth)  σ_rough=$(σ_rough)")
        @test σ_smooth > 0                         # smooth ⇒ exponential decay ⇒ raise p
        @test σ_smooth > σ_rough                   # rough decays slower ⇒ smaller σ ⇒ split h
    end

    @testset "input validation" begin
        p = 3
        dof = DofHandler(mesh, p)
        md = ModalDecay(ReferenceElement(T, p))
        @test_throws DimensionMismatch spectral_indicator(md, dof, zeros(T, ndofs(dof) + 1))
        md2 = ModalDecay(ReferenceElement(T, p + 1))
        @test_throws ArgumentError spectral_indicator(md2, dof, zeros(T, ndofs(dof)))
    end
end
