# src/Periodic.jl
# ---------------------------------------------------------------------------
# Translational periodic boundaries for the ray-shooting kernel.
#
# A periodic pair is two planar groups of boundary faces, `a` and `b`, such
# that translating every face of `a` by one vector `t` lands it on exactly
# one face of `b`. A ray that reaches `a` leaves the domain there and comes
# back in at the same point plus `t` on `b`, with its direction unchanged
# (and the reverse for `b`, with `-t`). Periodic faces never emit and never
# absorb: they are not radiation surfaces, only a statement that the domain
# repeats.
#
# The role of a group is declared by the user, never inferred: geometry can
# show that two groups *could* be periodic (`find_periodic_candidates`), but
# opposite walls of a rectangular cell match under a translation too, and
# they are usually walls. `.re2` BC codes do not settle it either: gmsh2nek
# writes every ordinary surface as the same code (e.g. "MSH").
# ---------------------------------------------------------------------------

module Periodic

using LinearAlgebra
using StaticArrays

import ..MeshIO: MeshData, SurfaceElement, _is_quad

export PeriodicPair, find_periodic_candidates

"""
    PeriodicPair

A checked periodic pair: groups `a` and `b` (tags into `mesh.group_tags`)
with `b = a + t` face for face.
"""
struct PeriodicPair
    a :: Int
    b :: Int
    t :: SVector{3,Float64}
end

_ncorners(e::SurfaceElement) = _is_quad(e.family) ? 4 : 3

_node(coords, k) = SVector{3,Float64}(coords[1,k], coords[2,k], coords[3,k])

"""Mean of an element's corner nodes. Used only as a matching key."""
function _corner_centroid(coords::Matrix{Float64}, e::SurfaceElement)
    nc = _ncorners(e)
    s  = zero(SVector{3,Float64})
    for k in 1:nc
        s += _node(coords, e.nodes[k])
    end
    return s / nc
end

"""Length scale for matching tolerances: the diagonal of the mesh's
bounding box."""
function _mesh_scale(mesh::MeshData)::Float64
    lo = vec(minimum(mesh.coords, dims=2))
    hi = vec(maximum(mesh.coords, dims=2))
    return max(norm(hi - lo), 1e-300)
end

"""Unit normal of the plane holding every node of group `g`, or `nothing`
if the group is not planar within `tol` (absolute distance)."""
function _group_plane(mesh::MeshData, g::Int, tol::Float64)
    ids = mesh.group_elems[g]
    isempty(ids) && return nothing
    c  = mesh.coords
    e1 = mesh.surface_elems[ids[1]]
    p1 = _node(c, e1.nodes[1])
    n  = if _ncorners(e1) == 4
        cross(_node(c, e1.nodes[3]) - p1,
              _node(c, e1.nodes[4]) - _node(c, e1.nodes[2]))
    else
        cross(_node(c, e1.nodes[2]) - p1, _node(c, e1.nodes[3]) - p1)
    end
    norm(n) > 0 || return nothing
    n = n / norm(n)
    for i in ids, k in mesh.surface_elems[i].nodes
        abs(dot(_node(c, k) - p1, n)) <= tol || return nothing
    end
    return n
end

"""Match every face of `ca` to a distinct face of `cb` with
`norm(ca[i] + t - cb[j]) <= tol`. Returns the index into `ca` of the first
face with no partner, or 0 if all match. Grid hashing with cell size `tol`,
searching the 27 neighbouring cells, finds every partner within `tol`."""
function _match_faces(ca::Vector{SVector{3,Float64}},
                      cb::Vector{SVector{3,Float64}},
                      t ::SVector{3,Float64}, tol::Float64)::Int
    cell(p) = (floor(Int, p[1]/tol), floor(Int, p[2]/tol),
               floor(Int, p[3]/tol))
    grid = Dict{NTuple{3,Int},Vector{Int}}()
    for (j, p) in enumerate(cb)
        push!(get!(() -> Int[], grid, cell(p)), j)
    end
    used = falses(length(cb))
    for (i, p) in enumerate(ca)
        q = p + t
        (cx, cy, cz) = cell(q)
        found = false
        for dx in -1:1, dy in -1:1, dz in -1:1
            for j in get(grid, (cx+dx, cy+dy, cz+dz), Int[])
                if !used[j] && norm(q - cb[j]) <= tol
                    used[j] = true
                    found = true
                    break
                end
            end
            found && break
        end
        found || return i
    end
    return 0
end

"""Translation `t` that would make group `b` the image of group `a`,
from the difference of their face-centroid means."""
function _pair_translation(ca, cb)
    return sum(cb) / length(cb) - sum(ca) / length(ca)
end

_group_name(mesh, g) = get(mesh.group_tags, g, "tag $g")

function _group_id(mesh::MeshData, x::Integer)::Int
    haskey(mesh.group_tags, x) ||
        error("periodic_pairs: unknown group tag $x. Known tags: " *
              "$(sort(collect(keys(mesh.group_tags)))).")
    return Int(x)
end
function _group_id(mesh::MeshData, x::AbstractString)::Int
    hits = [g for (g, nm) in mesh.group_tags if nm == x]
    length(hits) == 1 && return hits[1]
    isempty(hits) &&
        error("periodic_pairs: no group named \"$x\". Known names: " *
              "$(sort(collect(values(mesh.group_tags)))). For a .re2 " *
              "mesh, call split_groups_by_tag first.")
    error("periodic_pairs: group name \"$x\" is not unique " *
          "(tags $(sort(hits))); pass the tag instead.")
end

"""
    _resolve_periodic_pairs(mesh, pairs; rtol=1e-6) -> Vector{PeriodicPair}

Check user-declared periodic pairs and compute each translation. `pairs` is
a vector of 2-tuples of group names or tags, e.g. `[("MSH#3", "MSH#4")]`.
Errors, naming the offending group or face, unless for every pair: both
groups exist and differ, no group is in two pairs, both groups are planar,
they have the same face count, the translation is not parallel to their
plane, and every face of `a` translated by `t` lands on exactly one face of
`b`. Tolerances are `rtol` times the mesh's bounding-box diagonal.
"""
function _resolve_periodic_pairs(mesh::MeshData, pairs;
                                 rtol::Float64 = 1e-6)::Vector{PeriodicPair}
    out  = PeriodicPair[]
    isempty(pairs) && return out
    mesh.mesh_dim == 2 ||
        error("periodic_pairs is only supported for surface meshes " *
              "(mesh_dim = 2).")
    tol  = rtol * _mesh_scale(mesh)
    seen = Set{Int}()
    for pr in pairs
        length(pr) == 2 ||
            error("periodic_pairs: each entry must be a pair of groups, " *
                  "got $pr.")
        a = _group_id(mesh, pr[1]); b = _group_id(mesh, pr[2])
        na, nb = _group_name(mesh, a), _group_name(mesh, b)
        a == b && error("periodic_pairs: \"$na\" is paired with itself.")
        for g in (a, b)
            g in seen &&
                error("periodic_pairs: \"$(_group_name(mesh, g))\" " *
                      "appears in more than one pair.")
            push!(seen, g)
        end
        ea = mesh.surface_elems[mesh.group_elems[a]]
        eb = mesh.surface_elems[mesh.group_elems[b]]
        length(ea) == length(eb) ||
            error("periodic_pairs: \"$na\" has $(length(ea)) faces but " *
                  "\"$nb\" has $(length(eb)); a periodic pair must " *
                  "match face for face.")
        n = _group_plane(mesh, a, tol)
        n === nothing &&
            error("periodic_pairs: \"$na\" is not planar; only planar " *
                  "periodic boundaries are supported.")
        nrm_b = _group_plane(mesh, b, tol)
        nrm_b === nothing &&
            error("periodic_pairs: \"$nb\" is not planar; only planar " *
                  "periodic boundaries are supported.")
        abs(abs(dot(n, nrm_b)) - 1) <= 1e-8 ||
            error("periodic_pairs: \"$na\" and \"$nb\" are not parallel " *
                  "planes, so no translation maps one onto the other.")
        ca = [_corner_centroid(mesh.coords, e) for e in ea]
        cb = [_corner_centroid(mesh.coords, e) for e in eb]
        t  = _pair_translation(ca, cb)
        abs(dot(t, n)) > tol ||
            error("periodic_pairs: \"$na\" and \"$nb\" lie in the same " *
                  "plane; a periodic translation must move one onto the " *
                  "other.")
        bad = _match_faces(ca, cb, t, tol)
        bad == 0 ||
            error("periodic_pairs: face $(mesh.group_elems[a][bad]) of " *
                  "\"$na\" (centroid $(ca[bad])) has no partner in " *
                  "\"$nb\" under the translation $t.")
        push!(out, PeriodicPair(a, b, t))
    end
    return out
end

"""
    find_periodic_candidates(mesh; rtol=1e-6) -> Vector{NamedTuple}

List every pair of groups that *could* be a translational periodic pair:
both planar, same face count, not coplanar, and every face of one maps
onto a distinct face of the other under a single translation. Returns
named tuples `(a, b, name_a, name_b, translation, n_faces)` with `a < b`.

This only reports geometry and assigns no roles. Two opposite walls of a
rectangular cell match under a translation whether or not they are meant
to be periodic, so declare the ones that are with `periodic_pairs` in
[`compute_view_factors`](@ref RadiativeViewFactor.Assembly.compute_view_factors).
For a `.re2` mesh call
[`split_groups_by_tag`](@ref RadiativeViewFactor.MeshIO.split_groups_by_tag)
first, so each Gmsh physical surface is its own group.

Tolerances are `rtol` times the mesh's bounding-box diagonal.

```julia
mesh = split_groups_by_tag(load_re2("case.re2"))
for c in find_periodic_candidates(mesh)
    println(c.name_a, " <-> ", c.name_b, "  t = ", c.translation)
end
```
"""
function find_periodic_candidates(mesh::MeshData; rtol::Float64 = 1e-6)
    T   = NamedTuple{(:a, :b, :name_a, :name_b, :translation, :n_faces),
                     Tuple{Int,Int,String,String,SVector{3,Float64},Int}}
    out = T[]
    mesh.mesh_dim == 2 || return out
    tol = rtol * _mesh_scale(mesh)
    gs  = sort([g for g in keys(mesh.group_elems)
                if !isempty(mesh.group_elems[g])])
    planes = Dict(g => _group_plane(mesh, g, tol) for g in gs)
    cents  = Dict(g => [_corner_centroid(mesh.coords, mesh.surface_elems[i])
                        for i in mesh.group_elems[g]] for g in gs)
    for (ia, a) in enumerate(gs), b in gs[ia+1:end]
        na, nb = planes[a], planes[b]
        (na === nothing || nb === nothing) && continue
        length(cents[a]) == length(cents[b]) || continue
        abs(abs(dot(na, nb)) - 1) <= 1e-8 || continue
        t = _pair_translation(cents[a], cents[b])
        abs(dot(t, na)) > tol || continue
        _match_faces(cents[a], cents[b], t, tol) == 0 || continue
        push!(out, (a = a, b = b, name_a = _group_name(mesh, a),
                    name_b = _group_name(mesh, b), translation = t,
                    n_faces = length(cents[a])))
    end
    return out
end

end # module Periodic
