# src/Streaming.jl
# ---------------------------------------------------------------------------
# Sparse, streaming ray-shooting view factors for meshes too large for the
# dense N × N path. See streaming_plan.md for the design. So far this holds
# the pilot, `estimate_streaming_cost`, which traces a random sample of rows
# and extrapolates the size and run time of the full calculation.
# ---------------------------------------------------------------------------

module Streaming

using Random
using Statistics

import ..MeshIO:         MeshData, SurfaceElement
import ..Periodic:       PeriodicPair, _resolve_periodic_pairs
import ..RayTraceKernel: SceneBVH, build_scene_bvh, raytrace_element_sparse!

export estimate_streaming_cost

# bytes in a "%.8e" value, e.g. "1.23456789e-04"
const _NEK_VALUE_BYTES = 14

"""
    estimate_streaming_cost(mesh; n_rays=10_000, n_sample_rows=1000,
                            n_reverse_checks=4, rng=Random.default_rng(),
                            periodic_pairs=[], obstruction_groups=Int[],
                            max_visible_walls=10_000, verbose=true)
        -> NamedTuple

Pilot for the streaming Nek writer: trace a random sample of rows with
`raytrace_element_sparse!`, exactly as the full run would, and extrapolate
its size and run time. Run it with the production `n_rays`.

Rows come from the non-periodic elements of `mesh.surface_elems` (periodic
faces are not ray sources). Rows are traced on all threads.

**Reverse checks.** The upper triangle S holds one entry per unordered pair
{i, j} hit in either direction, so its size depends on how many hit pairs
are hit both ways, which one row alone cannot show. For each sampled row,
up to `n_reverse_checks` of the columns j it hit are traced too, and the
fraction `f` of directed entries (i, j) whose reverse (j, i) is also hit
is estimated (each check weighted by the number of entries it stands
for). Then

    directed nonzeros D = N_src × mean distinct hits per row
    upper nonzeros      = D × (1 - f/2)
    full-row nonzeros   = 2 × upper nonzeros

(full rows are what the Nek file holds, after symmetrisation).

The returned named tuple has:

- `N`, `n_sources`, `n_rays`, `n_sample_rows`, `threads`
- `hits_mean`, `hits_p99`, `hits_max`: distinct elements hit per row
- `reverse_fraction` (`f`, above) and `n_reverse_checked`
- `directed_nnz`, `upper_nnz`, `full_nnz`: estimated counts
- `trace_bytes`, `S_bytes`, `nek_bytes`: estimated file sizes, from the
  block format in streaming_plan.md §5 and from formatting the sampled
  lines (`nek_line_bytes` is their mean length)
- `visible_mean`, `visible_max_lower`: Nek per-row visible counts, the
  mean estimated from `full_nnz`, the max a lower bound (largest sampled
  one-way row)
- `escaped_fraction`, `absorbed_fraction`, `self_hit_rows`
- `sec_per_row`: wall time per sampled row at this thread count, and
  `trace_seconds`: `n_sources × sec_per_row`
- `scene_triangles`, `scene_build_seconds`, `peak_rss_bytes` (process
  peak resident memory after the scene is built and the sample traced)

Estimates come from a random sample of rows. They carry sampling error
and assume the sample represents the whole mesh.
"""
function estimate_streaming_cost(mesh::MeshData;
                                 n_rays            ::Int = 10_000,
                                 n_sample_rows     ::Int = 1000,
                                 n_reverse_checks  ::Int = 4,
                                 rng               ::AbstractRNG =
                                     Random.default_rng(),
                                 periodic_pairs    ::AbstractVector = Tuple[],
                                 obstruction_groups::Vector{Int} = Int[],
                                 max_visible_walls ::Int = 10_000,
                                 verbose           ::Bool = true)
    mesh.mesh_dim == 2 ||
        error("estimate_streaming_cost: ray shooting needs a surface mesh " *
              "(mesh_dim = 2).")
    n_rays >= 1 || error("n_rays must be positive.")
    elems  = mesh.surface_elems
    coords = mesh.coords
    N      = length(elems)

    periodic = _resolve_periodic_pairs(mesh, periodic_pairs)
    pgroups  = Set(g for pr in periodic for g in (pr.a, pr.b))
    sources  = [i for i in 1:N if elems[i].group ∉ pgroups]
    n_src    = length(sources)
    n_src > 0 || error("estimate_streaming_cost: no non-periodic elements.")

    tb = @elapsed scene = build_scene_bvh(coords, elems, mesh.group_tri_soup,
                                          obstruction_groups;
                                          periodic = periodic)
    verbose && println("Scene: $(length(scene.elem_of)) triangles, built in ",
                       round(tb, digits = 1), " s")

    ns    = min(n_sample_rows, n_src)
    rows  = sources[randperm(rng, n_src)[1:ns]]
    seeds = rand(rng, UInt64, ns)

    nt   = Threads.maxthreadid()
    bufs = [(Int32[], UInt32[], Int32[]) for _ in 1:nt]
    hits = Vector{Vector{Int32}}(undef, ns)
    nesc = zeros(Int, ns); nabs = zeros(Int, ns)

    # compile outside the timed loop
    let (c, k, b) = bufs[1]
        raytrace_element_sparse!(c, k, b, coords, elems[rows[1]], rows[1],
                                 scene, 1, Xoshiro(0))
    end

    verbose && println("Tracing $ns sample rows × $n_rays rays on ",
                       Threads.nthreads(), " threads …")
    tt = @elapsed Threads.@threads :static for s in 1:ns
        c, k, b = bufs[Threads.threadid()]
        i = rows[s]
        _, nesc[s], nabs[s] = raytrace_element_sparse!(
            c, k, b, coords, elems[i], i, scene, n_rays, Xoshiro(seeds[s]))
        hits[s] = copy(c)
    end
    sec_per_row = tt / ns

    # reverse checks: does a column j that row i hit also hit i back?
    rrng   = Xoshiro(rand(rng, UInt64))
    # (sample s, column j, seed, weight). Each check stands for
    # |hits_s| / k_s directed entries, so the weighted mean of `back` is
    # the fraction over all directed entries, not over rows.
    checks = Tuple{Int,Int,UInt64,Float64}[]
    for s in 1:ns
        h = hits[s]
        isempty(h) && continue
        k = min(n_reverse_checks, length(h))
        for j in h[randperm(rrng, length(h))[1:k]]
            push!(checks, (s, Int(j), rand(rrng, UInt64), length(h) / k))
        end
    end
    back = falses(length(checks))
    verbose && println("Tracing $(length(checks)) reverse-check rows …")
    Threads.@threads :static for q in eachindex(checks)
        c, k, b = bufs[Threads.threadid()]
        s, j, sd, _ = checks[q]
        raytrace_element_sparse!(c, k, b, coords, elems[j], j, scene,
                                 n_rays, Xoshiro(sd))
        i = Int32(rows[s])
        p = searchsortedfirst(c, i)
        back[q] = p <= length(c) && c[p] == i
    end
    w = [q[4] for q in checks]
    f = isempty(checks) ? 0.0 : sum(w[back]) / sum(w)

    nh        = length.(hits)
    hits_mean = mean(nh)
    srt       = sort(nh)
    hits_p99  = srt[clamp(ceil(Int, 0.99 * ns), 1, ns)]
    directed  = n_src * hits_mean
    upper     = directed * (1 - f / 2)
    full      = 2 * upper

    # trace block files: per row 3 × Int32 header, per entry Int32 + UInt32
    trace_bytes = n_src * 12 + directed * 8
    S_bytes     = (N + 1) * 8 + upper * 12
    # Nek: "N\n", one "i eg iface nvis\n" per row (all N, periodic too),
    # one "j eg iface F\n" per visible entry
    vis_mean   = full / n_src
    line_bytes = mean(ndigits(j) + ndigits(elems[j].eg) +
                      ndigits(elems[j].iface) + 3 + _NEK_VALUE_BYTES + 1
                      for h in hits for j in h)
    head_bytes = mean(ndigits(i) + ndigits(elems[i].eg) +
                      ndigits(elems[i].iface) + 4 for i in 1:N) +
                 ndigits(round(Int, vis_mean))
    nek_bytes  = ndigits(N) + 1 + N * head_bytes + full * line_bytes

    nesc_f = sum(nesc) / (ns * n_rays)
    nabs_f = sum(nabs) / (ns * n_rays)
    selfh  = count(s -> insorted(Int32(rows[s]), hits[s]), 1:ns)

    res = (N = N, n_sources = n_src, n_rays = n_rays, n_sample_rows = ns,
           threads = Threads.nthreads(),
           hits_mean = hits_mean, hits_p99 = hits_p99,
           hits_max = maximum(nh),
           reverse_fraction = f, n_reverse_checked = length(checks),
           directed_nnz = directed, upper_nnz = upper, full_nnz = full,
           trace_bytes = trace_bytes, S_bytes = S_bytes,
           nek_bytes = nek_bytes, nek_line_bytes = line_bytes,
           visible_mean = vis_mean, visible_max_lower = maximum(nh),
           escaped_fraction = nesc_f, absorbed_fraction = nabs_f,
           self_hit_rows = selfh,
           sec_per_row = sec_per_row, trace_seconds = n_src * sec_per_row,
           scene_triangles = length(scene.elem_of),
           scene_build_seconds = tb,
           peak_rss_bytes = Int(Sys.maxrss()))

    if verbose
        gb(x) = string(round(x / 2^30, digits = 2), " GiB")
        println("Pilot ($ns of $n_src source rows, $(N - n_src) periodic):")
        println("  distinct hits/row  mean ", round(hits_mean, digits = 1),
                ", p99 ", hits_p99, ", max ", res.hits_max)
        println("  reverse fraction f ", round(f, digits = 3), " (",
                length(checks), " checks)")
        println("  nonzeros  directed ", round(directed, sigdigits = 3),
                ", upper ", round(upper, sigdigits = 3),
                ", full ", round(full, sigdigits = 3))
        println("  disk  trace ", gb(trace_bytes), ", S ", gb(S_bytes),
                ", Nek ", gb(nek_bytes), " (",
                round(line_bytes, digits = 1), " B/line)")
        println("  Nek visible/row  mean ≈ ", round(vis_mean, digits = 1),
                ", max ≥ ", res.visible_max_lower,
                " (max_visible_walls = $max_visible_walls)")
        println("  rays  escaped ", nesc_f, ", absorbed ", nabs_f,
                ", rows with a self-hit ", selfh)
        println("  time  ", round(1e3 * sec_per_row, digits = 2),
                " ms/row on ", res.threads, " threads → full trace ≈ ",
                round(res.trace_seconds / 60, digits = 1), " min")
        println("  peak RSS ", gb(res.peak_rss_bytes))
    end
    vis_mean > max_visible_walls &&
        @warn "Estimated mean Nek visible count per row " *
              "($(round(vis_mean))) exceeds max_visible_walls = " *
              "$max_visible_walls."
    return res
end

end # module Streaming
