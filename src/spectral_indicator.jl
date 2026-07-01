# Per-element spectral-decay indicator — the ingredient for hp-adaptivity.
#
# The CG-SEM basis is nodal (GLL Lagrange), but the natural error/smoothness
# signal for a spectral method lives in the MODAL (Legendre) coefficients: for a
# smooth field the Legendre coefficients decay exponentially, and the tail of
# that spectrum is a direct, local, essentially-free proxy for the truncation
# error and the local smoothness. This module builds that spectrum per element
# and reduces it to two numbers used by an adaptive driver:
#
#   * a **truncation proxy** — the Persson–Peraire ratio (AIAA 2006-112): the
#     fraction of the element's modal energy sitting in the top mode. Large ⇒
#     under-resolved. No fit, robust at low degree.
#   * a **decay rate σ** — the slope of a least-squares fit to `log|aₘ|` vs mode
#     index over the upper modes (Mavriplis 1994, CMAME 116:77). Large ⇒ fast
#     decay ⇒ smooth ⇒ prefer p-refinement; small/negative ⇒ a kink or genuine
#     under-resolution ⇒ prefer h-refinement.
#
# Both are computed per coordinate direction (min σ / max proxy over directions)
# so anisotropy is caught. Everything here is element-local — no cross-element or
# cross-mortar communication — which is exactly why a modal indicator is cheaper
# than a residual/flux-jump one on a non-conforming mortar mesh.

using PolynomialBases: LobattoLegendre, legendre_vandermonde, legendre_M

"""
    ModalDecay{T}

Precomputed nodal→modal transform for a degree-`p` GLL element. `Vinv` is the
inverse Legendre Vandermonde on the reference GLL nodes (`a = Vinv * u_nodal`
maps 1D nodal values to Legendre modal coefficients `aₘ`, `m = 0..p`); `w` holds
the Legendre mode energies `‖Pₘ‖² = 2/(2m+1)` so the modal energy of a
coefficient is `aₘ² · w[m]`.
"""
struct ModalDecay{T<:AbstractFloat}
    p    :: Int
    Vinv :: Matrix{T}
    w    :: Vector{T}
end

"""
    ModalDecay(refel::ReferenceElement{T}) → ModalDecay{T}
    ModalDecay(::Type{T}, p::Integer) → ModalDecay{T}

Build the degree-`p` modal transform. The Vandermonde is built on the native
`[-1, 1]` GLL nodes (`LobattoLegendre(p)`), which — being defined by node
*ordering* only — matches the `[0, 1]` reference element node for node.
"""
function ModalDecay(refel::ReferenceElement{T}) where {T<:AbstractFloat}
    p = refel.p
    b = LobattoLegendre(p, T)
    V = legendre_vandermonde(b)                 # V[i, m+1] = Pₘ(xᵢ), standard Legendre
    Vinv = Matrix{T}(inv(V))
    w = Vector{T}((legendre_M(p, T)).diag)      # 2/(2m+1), length p+1
    return ModalDecay{T}(p, Vinv, w)
end
ModalDecay(::Type{T}, p::Integer) where {T<:AbstractFloat} = ModalDecay(ReferenceElement(T, p))

# Apply the (n×n) matrix `A` along dimension `d` of the D-dim array `X` (every
# axis length n). Used to tensor-contract the 1D nodal→modal transform onto each
# axis. `perm` swaps axes 1 and d and is its own inverse.
function _mode_apply(A::AbstractMatrix{T}, X::AbstractArray{T,D}, d::Int) where {T,D}
    n = size(X, 1)
    if d == 1
        return reshape(A * reshape(X, n, :), size(X))
    end
    perm = ntuple(i -> i == 1 ? d : (i == d ? 1 : i), Val(D))
    Xp = permutedims(X, perm)
    Yp = reshape(A * reshape(Xp, n, :), size(Xp))
    return permutedims(Yp, perm)
end

"""
    element_modal_coeffs(md::ModalDecay{T}, ulocal, ::Val{D}) → Array{T,D}

Legendre modal-coefficient tensor of a single element, given its `(p+1)ᴰ`
nodal values `ulocal` in column-major tensor order (the `DofHandler` local
layout). `a[i₁,…,i_D]` is the coefficient of `P_{i₁-1} ⊗ … ⊗ P_{i_D-1}`.
"""
function element_modal_coeffs(md::ModalDecay{T}, ulocal::AbstractVector, ::Val{D}) where {T,D}
    n = md.p + 1
    a = reshape(collect(T, ulocal), ntuple(_ -> n, Val(D)))
    for d in 1:D
        a = _mode_apply(md.Vinv, a, d)
    end
    return a
end

# Marginal modal-energy spectrum along axis `d`: `spec[m] = Σ E` over all other
# axes at index `m` along `d`, where `E` is the full modal-energy tensor.
function _marginal(E::AbstractArray{T,D}, d::Int) where {T,D}
    other = ntuple(i -> i < d ? i : i + 1, D - 1)   # (1..D) without d
    return vec(sum(E; dims = other))
end

# Decay rate σ = −slope of a least-squares line through `log(amplitude)` vs mode
# index, amplitude = √(modal energy). Fit spans all modes ABOVE the round-off
# floor, skipping the DC mode (mode 0, which carries the bulk and would bias the
# slope). Large σ ⇒ fast (exponential) decay ⇒ smooth ⇒ prefer p; small/negative
# ⇒ slow/algebraic decay (a kink or genuine under-resolution) ⇒ prefer h. `Inf`
# when the spectrum is fully floored (nothing left to resolve — σ is moot, since
# such an element has a tiny truncation proxy and will not be refined anyway).
function _decay_sigma(spec::AbstractVector{T}) where {T}
    n = length(spec)
    smax = maximum(spec)
    smax == 0 && return T(Inf)
    floorv = smax * eps(T) * 100                     # a hair above round-off
    sx = sy = sxx = sxy = zero(T)
    k = 0
    for m in 2:n                                      # skip DC (mode 0 = index 1)
        spec[m] <= floorv && continue                # dead mode carries no decay info
        x = T(m - 1)                                  # 0-based mode index
        y = log(sqrt(spec[m]))
        sx += x; sy += y; sxx += x * x; sxy += x * y
        k += 1
    end
    k < 2 && return T(Inf)
    denom = k * sxx - sx * sx
    denom == 0 && return T(Inf)
    slope = (k * sxy - sx * sy) / denom
    return -slope
end

# Reduce one element's modal tensor to (proxy, σ).
function _element_indicator(md::ModalDecay{T}, a::AbstractArray{T,D}) where {T,D}
    w = md.w
    E = similar(a)
    @inbounds for I in CartesianIndices(a)
        wp = one(T)
        for d in 1:D
            wp *= w[I[d]]
        end
        E[I] = a[I]^2 * wp
    end
    total = sum(E)
    total == 0 && return (zero(T), T(Inf))
    proxy = zero(T)
    sigma = T(Inf)
    for d in 1:D
        spec = _marginal(E, d)
        proxy = max(proxy, spec[end] / total)       # Persson–Peraire top-mode fraction
        sigma = min(sigma, _decay_sigma(spec))      # worst (slowest-decaying) direction
    end
    return (proxy, sigma)
end

"""
    spectral_indicator(md::ModalDecay, dof::DofHandler{D}, ug) → (; proxy, sigma)

Per-element spectral-decay indicator for the scalar global field `ug` (length
`ndofs(dof)`). Returns two `Ne`-length vectors:

  * `proxy[e] ∈ [0, 1]` — Persson–Peraire top-mode energy fraction (max over
    directions); larger ⇒ more under-resolved. Use to rank elements/regions.
  * `sigma[e]` — Legendre-coefficient decay rate (min over directions); larger ⇒
    smoother ⇒ prefer global-`p` refinement, smaller ⇒ prefer `h`-refinement.

Works on *any* iterate (a coarse seed, a warm-start, a not-yet-converged Newton
state) — it measures whether the current field is resolved by the current mesh,
independent of whether it solves any PDE.
"""
function spectral_indicator(md::ModalDecay{T}, dof::DofHandler{D}, ug::AbstractVector) where {T,D}
    md.p == dof.p || throw(ArgumentError("ModalDecay p=$(md.p) ≠ DofHandler p=$(dof.p)"))
    length(ug) == dof.ndofs ||
        throw(DimensionMismatch("ug has length $(length(ug)), expected ndofs=$(dof.ndofs)"))
    l2g = dof.local2global
    Ne = size(l2g, 2)
    proxy = Vector{T}(undef, Ne)
    sigma = Vector{T}(undef, Ne)
    ulocal = Vector{T}(undef, dof.nlocal)
    for e in 1:Ne
        @inbounds for i in 1:dof.nlocal
            ulocal[i] = T(ug[l2g[i, e]])
        end
        a = element_modal_coeffs(md, ulocal, Val(D))
        proxy[e], sigma[e] = _element_indicator(md, a)
    end
    return (; proxy, sigma)
end
