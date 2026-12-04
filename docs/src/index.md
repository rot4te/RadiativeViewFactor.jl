# RadiativeViewFactor.jl

A Julia package for computing **radiative view factors** between arbitrary surfaces
or curves. Meshes may be **structured or unstructured** and **1st- or 2nd-order**;
any [Gmsh](https://gmsh.info/)-readable format is supported, plus XML VTK (`.vtu`)
via an optional ReadVTK.jl extension and Nek5000/NekRS `.re2` meshes through a
built-in reader.

## Overview

RadiativeViewFactor.jl evaluates the double-surface integral that defines the
geometric view factor between pairs of finite surfaces. The geometry is supplied
as a mesh: the solver works from element node connectivity alone, so structured
and unstructured meshes are treated identically, and 1st- and 2nd-order elements
may be mixed freely. Three integration methods are available, chosen with
the `method` keyword of [`compute_view_factors`](@ref):

- **Ray-shooting Monte Carlo** (`method=:raytrace`, the default) —
  cosine-weighted rays shot from each element into the whole scene at once;
  the fastest method for large or obstructed 3D meshes, since obstruction and
  visibility fall out of the same BVH query. Supports translational periodic
  boundaries.
- **Gauss–Legendre quadrature** (`method=:quadrature`) — deterministic, with
  spectral convergence for smooth geometries; the method used for curve (2-D)
  meshes and self view factors. With `use_duffy=true`, the **Duffy
  transformation** regularizes Quad4/Quad8 element pairs sharing a vertex or
  edge, giving accurate results for inclined surfaces with common edges.
- **Monte Carlo pair-area sampling** (`method=:montecarlo`) — stratified
  sampling of point pairs on each element pair; adjacent and near pairs are
  patched with the Duffy transformation automatically.

All methods run on CPU and support **obstruction detection** via
BVH-accelerated ray casting. All three, obstruction, and the Duffy
transformation also run on GPU (CUDA and Metal) for 3-D surface meshes.

Beyond the integrators, the package can:

- restrict the radiating surface to a subset of groups while every group still
  shadows (`radiating_groups`), which cuts the cost from `O(N_total²)` to
  `O(N_radiating²)`
- skip element pairs that provably cannot see each other (`facing_cull`,
  on by default)
- check reciprocity and closure of a result, and enforce both on a closed
  enclosure (`enforce_closure`)
- treat pairs of planar boundaries as translationally periodic in ray
  shooting (`periodic_pairs`, with `find_periodic_candidates` to find them)
- write view factors for a Nek5000/NekRS surface-to-surface radiation case
  (`write_nekrs_view_factors`), or stream them straight to the file for meshes
  too large for a dense N × N matrix (`write_nekrs_view_factors_streaming`,
  sized beforehand with `estimate_streaming_cost`)

## Installation

```julia
using Pkg
Pkg.add("RadiativeViewFactor")
```

RadiativeViewFactor.jl is registered in the Julia General registry.

Requires Julia 1.10 or later.

For GPU support, install the relevant backend before loading the package:

```julia
Pkg.add("CUDA")   # NVIDIA
Pkg.add("Metal")  # Apple Silicon
```

For mesh visualisation:

```julia
Pkg.add("Plots")   # enables plot_mesh_normals
```

For loading XML VTK (`.vtu`) meshes:

```julia
Pkg.add("ReadVTK")
```

## Quick Example

```julia
using RadiativeViewFactor

mesh   = load_mesh("geometry.msh")
result = compute_view_factors(mesh)   # ray shooting, 10000 rays per element

i = findfirst(==("emitter"),  result.group_names)
j = findfirst(==("receiver"), result.group_names)
println("F(emitter → receiver) = ", result.F_group[i, j])

check_reciprocity(result)
check_closure(result)
```

!!! note "Upgrading from 0.1"
    Version 0.2.0 made ray shooting the default method and `verbose=false`
    the default for `compute_view_factors`. Calls that relied on the old
    quadrature default now need `method=:quadrature`; the `raytrace=` and
    `monte_carlo=` switches still work but are deprecated in favour of
    `method=:raytrace` and `method=:montecarlo`. See
    [Choosing the method](@ref).

## Contents

```@contents
Pages = [
    "manual/getting_started.md",
    "manual/mesh_requirements.md",
    "manual/integration_methods.md",
    "manual/obstruction.md",
    "manual/gpu.md",
    "manual/visualisation.md",
    "manual/performance.md",
    "theory.md",
    "api.md",
    "references.md",
    "citing.md",
]
Depth = 2
```
