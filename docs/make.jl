# Generate the documentation from the repository root with:
#
#     julia --project=docs -e '
#         using Pkg
#         Pkg.develop(PackageSpec(path="."))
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
