# Generate the documentation from the repository root with the commands below.
# (HexMeshes 2.x is not registered yet, so point `develop` at a checkout of it.)
#
#     julia --project=docs -e '
#         using Pkg
#         Pkg.develop([PackageSpec(path="../HexMeshes"), PackageSpec(path=".")])
#         Pkg.instantiate()'
#     julia --project=docs docs/make.jl

using Documenter
using HexCGSEM

makedocs(;
    sitename="HexCGSEM",
    format=Documenter.HTML(),
    modules=[HexCGSEM],
    pages=["Home" => "index.md", "API reference" => "api.md"],
)

deploydocs(; repo="github.com/eschnett/HexCGSEM.jl.git", devbranch="main", push_preview=true)
