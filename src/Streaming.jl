# src/Streaming.jl
# ---------------------------------------------------------------------------
# Sparse, streaming ray-shooting view factors for meshes too large for the
# dense N × N path. See streaming_plan.md for the design.
#
# - `estimate_streaming_cost` (pilot) traces a random sample of rows and
#   extrapolates the size and run time of the full calculation.
# - `write_nekrs_view_factors_streaming` runs the full calculation with
#   sparse rows held in RAM: trace (stage A), merge the two directed
#   estimates of each pair into the upper triangle S (stage B), enforce
#   closure on S (stage C), write the Nek file (stage D). Nothing N × N is
#   ever allocated.
# ---------------------------------------------------------------------------

module Streaming

using Printf
using Random
using Statistics

import ..MeshIO:         MeshData, SurfaceElement
import ..ViewFactorKernel: precompute_quad
import ..Periodic:       PeriodicPair, _resolve_periodic_pairs
import ..RayTraceKernel: SceneBVH, build_scene_bvh, raytrace_element_sparse!

export estimate_streaming_cost, write_nekrs_view_factors_streaming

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

# ---------------------------------------------------------------------------
# Streaming writer
# ---------------------------------------------------------------------------

"""Stage A. Trace every source row with its own RNG, built from `seeds[i]`
exactly as the dense path builds `row_rngs[i]`, so the hits are identical.
Rows run in chunks on all threads, each task with its own buffers. Returns
per-row sorted hit columns and counts (empty for non-sources) and the
total escaped and absorbed ray counts."""
function _stream_trace(mesh::MeshData, scene::SceneBVH, source::Vector{Bool},
                       proto::AbstractRNG, seeds::Vector{UInt64},
                       n_rays::Int, verbose::Bool)
    elems  = mesh.surface_elems
    coords = mesh.coords
    N      = length(elems)
    cols   = [Int32[]  for _ in 1:N]
    cnts   = [UInt32[] for _ in 1:N]
    nesc   = zeros(Int, N)
    nabs   = zeros(Int, N)
    rows   = findall(source)
    nchunk = max(1, min(length(rows), 16 * Threads.nthreads()))
    chunks = collect(Iterators.partition(rows, cld(length(rows), nchunk)))
    done   = Threads.Atomic{Int}(0)
    step   = max(1, length(chunks) ÷ 10)
    @sync for ch in chunks
        Threads.@spawn begin
            c = Int32[]; k = UInt32[]; b = Int32[]
            for i in ch
                rng = Random.seed!(copy(proto), seeds[i])
                _, nesc[i], nabs[i] = raytrace_element_sparse!(
                    c, k, b, coords, elems[i], i, scene, n_rays, rng)
                cols[i] = copy(c); cnts[i] = copy(k)
            end
            d = Threads.atomic_add!(done, 1) + 1
            verbose && d % step == 0 &&
                println("  … traced $d / $(length(chunks)) chunks")
        end
    end
    return cols, cnts, sum(nesc), sum(nabs)
end

"""Stage B. Merge the directed hit counts into the upper triangle of the
symmetric matrix S (diagonal included), in CSR form with ascending columns:

    S_pq = 0.5 * ((c_pq / n_rays) * A_p + (c_qp / n_rays) * A_q),  p < q
    S_pp = (c_pp / n_rays) * A_p     (periodic self-images only)

the same expression, in the same operation order, as the dense path's
reciprocity averaging (`Assembly._compute_cpu_raytrace`). `cols`/`cnts`
are emptied as they are consumed."""
function _upper_from_hits(cols::Vector{Vector{Int32}},
                          cnts::Vector{Vector{UInt32}},
                          A::Vector{Float64}, n_rays::Int)
    N = length(cols)
    # records per upper row p: (q, c_pq, c_qp)
    len = zeros(Int, N)
    for i in 1:N, j in cols[i]
        len[min(i, Int(j))] += 1
    end
    off = Vector{Int}(undef, N + 1); off[1] = 1
    for p in 1:N; off[p+1] = off[p] + len[p]; end
    nrec = off[N+1] - 1
    rq = Vector{Int32}(undef, nrec)
    rf = Vector{UInt32}(undef, nrec)
    rb = Vector{UInt32}(undef, nrec)
    fill!(len, 0)
    # i ascending: row p gets its own entries (q >= p, ascending) first,
    # then reverse entries from rows i > p in ascending i
    for i in 1:N
        ci = cols[i]; ki = cnts[i]
        @inbounds for t in eachindex(ci)
            j = Int(ci[t])
            if j >= i
                pos = off[i] + len[i]; len[i] += 1
                rq[pos] = Int32(j); rf[pos] = ki[t]; rb[pos] = 0
            else
                pos = off[j] + len[j]; len[j] += 1
                rq[pos] = Int32(i); rf[pos] = 0; rb[pos] = ki[t]
            end
        end
        cols[i] = Int32[]; cnts[i] = UInt32[]
    end
    # merge each row's two ascending runs, summing equal columns
    rowptr = Vector{Int64}(undef, N + 1); rowptr[1] = 1
    col = Int32[];  sizehint!(col, nrec)
    val = Float64[]; sizehint!(val, nrec)
    for p in 1:N
        a = off[p]; e = off[p+1] - 1
        m = a                      # end of the own-entry run
        while m <= e && rb[m] == 0
            m += 1
        end
        x = a; y = m
        while x < m || y <= e
            if y > e || (x < m && rq[x] < rq[y])
                q = rq[x]; f = rf[x]; g = UInt32(0); x += 1
            elseif x >= m || rq[y] < rq[x]
                q = rq[y]; f = UInt32(0); g = rb[y]; y += 1
            else
                q = rq[x]; f = rf[x]; g = rb[y]; x += 1; y += 1
            end
            v = if q == p
                (f / n_rays) * A[p]
            else
                0.5 * ((f / n_rays) * A[p] + (g / n_rays) * A[q])
            end
            push!(col, q); push!(val, v)
        end
        rowptr[p+1] = length(col) + 1
    end
    return rowptr, col, val
end

"""Stage C. The dense `enforce_closure` iteration run on the upper
triangle of S alone (streaming_plan.md §3.3). With `r_i = Σ_j S_ij / A_i`
the dense matrix is `F_ij = S_ij / (A_i r_i)`, and each later iteration's
symmetrisation is `S_ij ← ½ S_ij (1/r_i + 1/r_j)`. Residuals and the stop
test mirror the dense loop step for step. `val` is updated in place.
Returns `(r, row_err, rec_err, n_iter)`; `r_i = 1` for rows with no
entries."""
function _sparse_closure!(rowptr::Vector{Int64}, col::Vector{Int32},
                          val::Vector{Float64}, A::Vector{Float64};
                          iters::Int = 200, tol::Float64 = 1e-12)
    N  = length(A)
    r  = ones(Float64, N)
    rs = zeros(Float64, N)
    row_err = rec_err = NaN
    it = 0
    for k in 1:iters
        it = k
        if k > 1                                   # symmetrise A F
            @inbounds for p in 1:N, t in rowptr[p]:rowptr[p+1]-1
                q = col[t]
                val[t] = 0.5 * val[t] * (1 / r[p] + 1 / r[q])
            end
        end
        fill!(rs, 0.0)                             # row sums of S
        @inbounds for p in 1:N, t in rowptr[p]:rowptr[p+1]-1
            q = col[t]; v = val[t]
            rs[p] += v
            q != p && (rs[q] += v)
        end
        row_err = 0.0
        @inbounds for i in 1:N
            if rs[i] > 0
                r[i] = rs[i] / A[i]
                row_err = max(row_err, abs(r[i] - 1.0))
            else
                r[i] = 1.0
            end
        end
        num = 0.0; den = 0.0                       # reciprocity of A F
        @inbounds for p in 1:N, t in rowptr[p]:rowptr[p+1]-1
            q = col[t]; v = val[t]
            a = v / r[p]; b = v / r[q]
            num = max(num, abs(a - b))
            den = max(den, a, b)
        end
        rec_err = num / max(den, 1e-30)
        (row_err < tol && rec_err < tol) && break
    end
    return r, row_err, rec_err, it
end

"""Transpose of the strict upper part of S: for each row q, the entries
(p, S_pq) with p < q, in ascending p."""
function _lower_of(rowptr::Vector{Int64}, col::Vector{Int32},
                   val::Vector{Float64})
    N = length(rowptr) - 1
    len = zeros(Int, N)
    for p in 1:N, t in rowptr[p]:rowptr[p+1]-1
        q = col[t]; q != p && (len[q] += 1)
    end
    lptr = Vector{Int64}(undef, N + 1); lptr[1] = 1
    for q in 1:N; lptr[q+1] = lptr[q] + len[q]; end
    lcol = Vector{Int32}(undef, lptr[N+1] - 1)
    lval = Vector{Float64}(undef, lptr[N+1] - 1)
    fill!(len, 0)
    for p in 1:N, t in rowptr[p]:rowptr[p+1]-1
        q = col[t]
        q == p && continue
        pos = lptr[q] + len[q]; len[q] += 1
        lcol[pos] = Int32(p); lval[pos] = val[t]
    end
    return lptr, lcol, lval
end

"""Stage D. Write the Nek file from S, row by row, j ascending, in the
format and with the filter of `write_nekrs_view_factors`:
`F_ij = (S_ij / A_i) / r_i`, kept if `j != i` and `F_ij > tol`. Writes to
`path * ".tmp"` and renames on success. Returns the largest per-row
visible count."""
function _write_nek_rows(path::AbstractString, elems::Vector{SurfaceElement},
                         rowptr, col, val, lptr, lcol, lval,
                         A::Vector{Float64}, r::Vector{Float64},
                         tol::Float64)
    N   = length(elems)
    tmp = path * ".tmp"
    js  = Int32[]; fs = Float64[]
    max_vis = 0
    open(tmp, "w") do io
        println(io, N)
        for i in 1:N
            empty!(js); empty!(fs)
            Ai = A[i]; ri = r[i]
            for t in lptr[i]:lptr[i+1]-1           # j < i
                F = (lval[t] / Ai) / ri
                F > tol && (push!(js, lcol[t]); push!(fs, F))
            end
            for t in rowptr[i]:rowptr[i+1]-1       # j >= i
                j = col[t]
                j == i && continue
                F = (val[t] / Ai) / ri
                F > tol && (push!(js, j); push!(fs, F))
            end
            max_vis = max(max_vis, length(js))
            ei = elems[i]
            println(io, i, " ", ei.eg, " ", ei.iface, " ", length(js))
            for k in eachindex(js)
                ej = elems[js[k]]
                @printf(io, "%d %d %d %.8e\n", js[k], ej.eg, ej.iface,
                        fs[k])
            end
        end
    end
    mv(tmp, path; force = true)
    return max_vis
end

"""
    write_nekrs_view_factors_streaming(path, mesh;
        n_rays=10_000, rng=Random.default_rng(), nquad=4,
        obstruction_groups=Int[], periodic_pairs=[],
        closure_iters=200, closure_tol=1e-12, tol=0.0,
        max_visible_walls=10_000, max_walls=4_000_000,
        verbose=true) -> Int

Compute ray-shooting view factors, enforce closure and reciprocity, and
write them to `path` in the format of
[`write_nekrs_view_factors`](@ref RadiativeViewFactor.NekExport.write_nekrs_view_factors),
without ever forming an N × N matrix. Use it when the dense chain

```julia
r = compute_view_factors(mesh; method=:raytrace, n_rays, rng, ...)
write_nekrs_view_factors(path, enforce_closure(r, mesh), mesh; tol)
```

does not fit in memory. For the same `mesh`, `n_rays`, `rng` state and
options it traces the same rays and writes the same file, up to
floating-point summation order in the closure step (printed values may
differ in the last digit).

Memory is O(N + number of nonzero view factors): rows are traced into
sparse lists, merged into the upper triangle of the symmetric matrix
`Aᵢ Fᵢⱼ`, and closed there with the same iteration as
[`enforce_closure`](@ref RadiativeViewFactor.Results.enforce_closure).
Run [`estimate_streaming_cost`](@ref) first to size it.

`mesh` must come from `load_re2` (every element needs a Nek `(eg, iface)`
identity). Faces in `periodic_pairs` (see
[`compute_view_factors`](@ref RadiativeViewFactor.Assembly.compute_view_factors))
are written with no visible faces. Any other face whose row is empty after
tracing (no ray from it hit anything and nothing hit it) raises an error,
since closure is undefined for it.

`tol`, `max_visible_walls` and `max_walls` are as in
`write_nekrs_view_factors`. The file is written to `path * ".tmp"` and
renamed when complete. Returns `N`.
"""
function write_nekrs_view_factors_streaming(path::AbstractString,
        mesh::MeshData;
        n_rays            ::Int            = 10_000,
        rng               ::AbstractRNG    = Random.default_rng(),
        nquad             ::Int            = 4,
        obstruction_groups::Vector{Int}    = Int[],
        periodic_pairs    ::AbstractVector = Tuple[],
        closure_iters     ::Int            = 200,
        closure_tol       ::Float64        = 1e-12,
        tol               ::Float64        = 0.0,
        max_visible_walls ::Int            = 10_000,
        max_walls         ::Int            = 4_000_000,
        verbose           ::Bool           = true)::Int
    elems = mesh.surface_elems
    N     = length(elems)
    mesh.mesh_dim == 2 ||
        error("write_nekrs_view_factors_streaming: ray shooting needs a " *
              "surface mesh (mesh_dim = 2).")
    all(e -> e.eg > 0 && 1 <= e.iface <= 6, elems) ||
        error("write_nekrs_view_factors_streaming requires a mesh loaded " *
              "with load_re2 (every SurfaceElement needs a Nek (eg,iface) " *
              "identity); got elements with eg=0/iface=0.")
    1 <= n_rays <= typemax(UInt32) ||
        error("n_rays must be in 1:$(typemax(UInt32)).")
    N < typemax(Int32) || error("N = $N is too large for Int32 indices.")
    N > max_walls &&
        @warn "N=$N boundary faces exceeds max_walls=$max_walls; increase " *
              "the `max_walls` parameter in view_factors/VIEW_FACTORS " *
              "before running the NekRS case."

    periodic = _resolve_periodic_pairs(mesh, periodic_pairs)
    pgroups  = Set(g for pr in periodic for g in (pr.a, pr.b))
    source   = [e.group ∉ pgroups for e in elems]

    verbose && println("Streaming view factors: $N faces ",
                       "($(count(source)) sources), n_rays=$n_rays, ",
                       "$(Threads.nthreads()) threads")
    # Same RNG draws, in the same order, as the dense path's
    # `row_rngs = [Random.seed!(copy(rng), rand(rng, UInt64)) for _ in 1:N]`
    # (reseeding fixes the whole state, so the copy can be taken once).
    proto = copy(rng)
    seeds = [rand(rng, UInt64) for _ in 1:N]

    t0 = time()
    scene = build_scene_bvh(mesh.coords, elems, mesh.group_tri_soup,
                            obstruction_groups; periodic = periodic)
    A = zeros(Float64, N)
    Threads.@threads for i in 1:N
        A[i] = precompute_quad(mesh.coords, elems[i], nquad,
                               mesh.mesh_dim).Li
    end
    verbose && println("  scene + areas: ", round(time() - t0, digits = 1),
                       " s")

    t0 = time()
    cols, cnts, nesc, nabs = _stream_trace(mesh, scene, source, proto,
                                           seeds, n_rays, verbose)
    scene = nothing
    nsrc  = count(source)
    verbose && println("  stage A (trace): ", round(time() - t0, digits = 1),
                       " s; escaped ", nesc / (nsrc * n_rays),
                       ", absorbed ", nabs / (nsrc * n_rays))

    t0 = time()
    rowptr, col, val = _upper_from_hits(cols, cnts, A, n_rays)
    cols = cnts = nothing
    GC.gc()
    verbose && println("  stage B (merge): ", round(time() - t0, digits = 1),
                       " s; ", length(val), " upper entries")

    # every non-periodic face must take part in the exchange
    touched = falses(N)
    for p in 1:N, t in rowptr[p]:rowptr[p+1]-1
        touched[p] = true; touched[col[t]] = true
    end
    dead = [i for i in 1:N if source[i] && !touched[i]]
    isempty(dead) ||
        error("write_nekrs_view_factors_streaming: $(length(dead)) " *
              "non-periodic face(s) exchange nothing (no ray from them " *
              "hit a front face and none hit them), so closure is " *
              "undefined; first: $(dead[1:min(10, end)]). Check for an " *
              "open boundary, wrong normals, or too few rays.")

    t0 = time()
    r, row_err, rec_err, nit = _sparse_closure!(rowptr, col, val, A;
                                                iters = closure_iters,
                                                tol = closure_tol)
    verbose && println("  stage C (closure): ", round(time() - t0,
                       digits = 1), " s; $nit iterations, row-sum ",
                       "residual $row_err, reciprocity residual $rec_err")

    t0 = time()
    lptr, lcol, lval = _lower_of(rowptr, col, val)
    max_vis = _write_nek_rows(path, elems, rowptr, col, val,
                              lptr, lcol, lval, A, r, tol)
    verbose && println("  stage D (write): ", round(time() - t0, digits = 1),
                       " s; ", round(filesize(path) / 2^30, digits = 2),
                       " GiB, max $max_vis visible faces/wall")
    max_vis > max_visible_walls &&
        @warn "Largest per-wall visible-face count ($max_vis) exceeds " *
              "max_visible_walls=$max_visible_walls; increase the " *
              "`max_visible_walls` parameter in view_factors/VIEW_FACTORS " *
              "before running the NekRS case, or raise `tol`."
    verbose && println("Wrote $N walls to $path.")
    return N
end

end # module Streaming
