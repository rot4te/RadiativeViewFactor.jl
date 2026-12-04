# Getting Started

## Loading a mesh

`load_mesh` reads any format the Gmsh SDK can open — `.msh` (v2.2 and v4),
`.stl`, `.step`/`.stp`, Nastran, `.med`, legacy `.vtk`, and more. It
auto-detects XML VTK (`.vtu`) files, which are read through ReadVTK.jl, and
Nek5000/NekRS `.re2` files, which are read by a built-in parser. Meshes may be
structured or unstructured, with 1st- or 2nd-order elements (or a mix).

Radiating geometry is partitioned by named groups (**Physical Surface** in 3D,
**Physical Curve** in 2D). Formats without named groups (e.g. STL) fall back to
a single `"default"` group.

```julia
using RadiativeViewFactor

# 3D surface mesh (default)
mesh = load_mesh("geometry.msh")

# 2D planar curve mesh
mesh = load_mesh("planar.msh"; surface_dim=1)

# Other formats are detected from the extension
mesh = load_mesh("part.stl")
mesh = load_mesh("assembly.step")

# XML VTK (.vtu) requires ReadVTK in scope
using ReadVTK
mesh = load_mesh("grid.vtu")

# Nek5000/NekRS mesh: boundary faces of the hex volume mesh
mesh = load_mesh("case.re2")
```

See [Mesh Requirements](@ref) for supported element types, normal orientation,
and format-specific behaviour.

## Computing view factors

```julia
result = compute_view_factors(mesh)
```

This shoots 10000 cosine-weighted rays from every element (ray-shooting Monte
Carlo, the default method) and returns a [`ViewFactorResult`](@ref) containing
view factors at both the element level (`F_elem`) and the physical-group level
(`F_group`), along with the element and group areas (`A_elem`, `A_group`;
lengths for curve meshes). The call is quiet; pass `verbose=true` for progress
and row-sum diagnostics.

The integration method is chosen with the `method` keyword — see
[Integration Methods](@ref):

```julia
# more rays, reproducible
using Random
compute_view_factors(mesh; n_rays=50_000, rng=Xoshiro(1))
# deterministic Gauss–Legendre quadrature
compute_view_factors(mesh; method=:quadrature, nquad=4)
# quadrature with the Duffy transformation near singularities
compute_view_factors(mesh; method=:quadrature, nquad=6, use_duffy=true)
# pair-area Monte Carlo
compute_view_factors(mesh; method=:montecarlo, n_samples=5000)
```

Curve meshes (`surface_dim=1`) and `self_vf=true` are computed by quadrature
when no `method` is given, since ray shooting supports neither.

In ray shooting every radiating element already blocks every other one.
`obstruction_groups` matters for the other two methods, which only test
visibility against the groups listed there:

```julia
compute_view_factors(mesh; method=:quadrature, nquad=4, obstruction_groups=[3])
```

## Reading the result

The rows and columns of `F_group` correspond to physical groups in the order
given by `result.group_tags` (sorted) and `result.group_names`:

```julia
# Print all group names
println(result.group_names)

# Look up a specific pair by name
i = findfirst(==("hotplate"),  result.group_names)
j = findfirst(==("coldplate"), result.group_names)
println("F(hotplate → coldplate) = ", result.F_group[i, j])
```

`F_group[i, j]` is the view factor **from** group `i` **to** group `j`.

## Validation checks

```julia
check_reciprocity(result)   # verifies Aᵢ Fᵢⱼ ≈ Aⱼ Fⱼᵢ
check_closure(result)       # verifies no row sum exceeds 1
```

Both return a `Bool` and print what they measured (the maximum relative
reciprocity error, and the row-sum range). `check_closure` only fails when a row
sum is *above* 1 (by more than `tol`); row sums *below* 1 are expected for open
geometries where radiation escapes through open boundaries.

For a **closed** enclosure, [`enforce_closure`](@ref) returns a copy of the
result whose `F_elem` satisfies both reciprocity and `Σⱼ Fᵢⱼ = 1`, iterating
until both residuals fall below `tol` (default `1e-12`) or `iters` (default
200) is reached. This matters when the view factors feed a radiosity solve,
because a small row-sum error is multiplied by the (large) radiosity and can
swamp a small net flux:

```julia
result = enforce_closure(result, mesh; verbose=true)  # prints the residuals
```

The iteration does not always reach `1e-12` within 200 iterations: on the
repository's `test/tall_cavity.re2` (ray shooting, 2000 rays) it stops at a
row-sum residual of about `1e-8`. Check the printed residuals; raising `iters`
continues the iteration.

Do not use it on an open enclosure — including any result computed with
`radiating_groups` — since it would force rows to sum to 1 and invent
radiation that is not there.

## Computing one pair of surfaces in a crowded mesh

Assembly is dense over whatever it is handed, so a mesh full of shadowing bodies
costs `O(N_total²)` even when only one pair of surfaces is wanted.
`radiating_groups` restricts the radiating set while every group still
obstructs:

```julia
all_tags = collect(keys(mesh.group_tags))
result = compute_view_factors(mesh; method=:quadrature, nquad=4,
                              radiating_groups   = [wall_tag, pin_tag],
                              obstruction_groups = all_tags)
```

The returned `F_group` covers only the radiating groups, and the enclosure is
deliberately open, so use `check_reciprocity` (not `check_closure`) to validate
it. See [Obstruction Detection](@ref).

## Periodic boundaries

Ray shooting can treat a pair of planar boundary groups as translationally
periodic: a ray that reaches one group re-enters through the other at the
same point plus the translation, with its direction unchanged, as if the
domain repeated forever. Periodic faces neither emit nor absorb; they stay in
the result (so its rows still match the mesh) with zero rows and columns.

Geometry alone cannot tell a periodic pair from two walls that happen to match
under a translation, so the pairs are declared, and the code computes and
checks the translation. [`find_periodic_candidates`](@ref) lists every pair of
groups that *could* be periodic:

```julia
mesh = split_groups_by_tag(load_re2("case.re2"))  # one group per Gmsh surface
for c in find_periodic_candidates(mesh)
    println(c.name_a, " <-> ", c.name_b, "  t = ", c.translation)
end

result = compute_view_factors(mesh; periodic_pairs=[("MSH#3", "MSH#4")])
```

Each declared pair must be two parallel planar groups that match face for face
under one translation; anything else is an error naming the offending group or
face. Every group not listed is an ordinary diffuse surface. Periodic
boundaries are available with `method=:raytrace` on the CPU only.

## Nek5000/NekRS export

A mesh loaded from a `.re2` file remembers each boundary face's Nek
`(element, face)` identity, so its view factors can be written straight back out
for the Nek-VF surface-to-surface radiation module:

```julia
mesh   = load_mesh("case.re2")
result = compute_view_factors(mesh)
result = enforce_closure(result, mesh)   # the enclosure is closed
write_nekrs_view_factors("case.vf", result, mesh)
```

See [`write_nekrs_view_factors`](@ref). Periodic faces are written with no
visible faces (`nvis = 0`).

### Meshes too large for a dense matrix

`compute_view_factors` holds the dense N × N matrix `F_elem`: about 51 GB at
N = 80,000. [`write_nekrs_view_factors_streaming`](@ref) runs the same ray
shooting, reciprocity averaging and closure on sparse rows and writes the file
directly, so its memory grows with the number of nonzero view factors instead
of N². Size the run first with [`estimate_streaming_cost`](@ref), which traces
a random sample of rows and predicts the file size, memory and time:

```julia
mesh = split_groups_by_tag(load_re2("case.re2"))
pp   = [("MSH#3", "MSH#4")]
estimate_streaming_cost(mesh; n_rays=10_000, periodic_pairs=pp)
write_nekrs_view_factors_streaming("case.vf", mesh; n_rays=10_000,
                                   periodic_pairs=pp)
```

For the same mesh, `n_rays`, RNG state and options it writes the same file as
`compute_view_factors` → `enforce_closure` → `write_nekrs_view_factors`, up to
the last printed digit. See [Memory](@ref) in the Performance Guide.
