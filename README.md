# RadiativeViewFactor.jl

[![CI](https://github.com/rot4te/RadiativeViewFactor.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/rot4te/RadiativeViewFactor.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/github/rot4te/RadiativeViewFactor.jl/branch/main/graph/badge.svg)](https://app.codecov.io/github/rot4te/RadiativeViewFactor.jl)
[![Docs (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://rot4te.github.io/RadiativeViewFactor.jl/dev/)

A Julia package for computing radiative view factors between arbitrary
surfaces (3-D) or curves (2-D) on structured or unstructured meshes of
first- or second-order triangles, quadrilaterals, and lines, mixable within
one mesh. Any format readable with [Gmsh](https://gmsh.info/) is supported,
plus XML VTK (`.vtu`) via an optional ReadVTK.jl extension, and
Nek5000/NekRS .re2 files. Integration is by ray-shooting Monte Carlo (the
default), Gauss-Legendre quadrature with optional Sauter-Schwab-type Duffy
transformation of singular element pairs, or Monte Carlo pair-area
sampling, all with BVH-accelerated obstruction. Runs multi-threaded on the
CPU and on NVIDIA CUDA and Apple Metal GPUs via KernelAbstractions.jl.
View factors can be written for NekRS radiation cases, including through a
sparse streaming writer for meshes too large for a dense view-factor
matrix.

## Quick Start

### 3D surface mesh

```julia
using RadiativeViewFactor

mesh   = load_mesh("geometry.msh")   # surface_dim=2 is the default
result = compute_view_factors(mesh)  # ray shooting, 10000 rays/element

# F_group[i,j] = view factor from group_names[i] to group_names[j]
println(result.group_names)
println(result.F_group)

# Look up a specific pair by name
i = findfirst(==("emitter"),  result.group_names)
j = findfirst(==("receiver"), result.group_names)
println("F(emitter → receiver) = ", result.F_group[i, j])

check_reciprocity(result)   # prints max relative error of Aᵢ Fᵢⱼ = Aⱼ Fⱼᵢ
check_closure(result)       # prints row-sum range
```

### Ray-shooting options

```julia
using Random
result = compute_view_factors(mesh; n_rays=50_000, rng=Xoshiro(42))

# progress and row-sum diagnostics (quiet by default)
result = compute_view_factors(mesh; verbose=true)

# compute on Nvidia or Apple GPU architecture
using CUDA   # or Metal
result = compute_view_factors(mesh; backend=CUDABackend() #= MetalBackend() =#)
```

### Deterministic quadrature

```julia
result = compute_view_factors(mesh; method=:quadrature, nquad=4)

# Duffy transformation for Quad4/Quad8 pairs sharing a corner or edge
result = compute_view_factors(mesh; method=:quadrature, nquad=6, use_duffy=true)
```

Curve (2-D) meshes and `self_vf=true` use quadrature automatically, since
ray shooting does not support them.

### Pair-area Monte Carlo

```julia
using Random
result = compute_view_factors(mesh; method=:montecarlo, n_samples=50000,
                               rng=MersenneTwister(42))
```

### NekRS export

```julia
mesh = split_groups_by_tag(load_re2("case.re2"))

# periodic caps: find candidate pairs, then declare the ones that are periodic
find_periodic_candidates(mesh)
pp = [("MSH#3", "MSH#4")]

# small meshes: dense matrix, then exact closure
result = compute_view_factors(mesh; periodic_pairs=pp)
write_nekrs_view_factors("case.vf", enforce_closure(result, mesh), mesh)

# large meshes: size the run, then stream it without an N × N matrix
estimate_streaming_cost(mesh; n_rays=10_000, periodic_pairs=pp)
write_nekrs_view_factors_streaming("case.vf", mesh; n_rays=10_000,
                                   periodic_pairs=pp)
```

Version 0.2.0 made ray shooting the default; calls that relied on the old
quadrature default need `method=:quadrature`. See `changelog.md`.
