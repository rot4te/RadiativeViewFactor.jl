# Plan: streaming ray-shooting view factors for large meshes

Status: proposal, not implemented. Written 2026-12-03.

## 1. Goal

Produce a NekRS view-factor file (`vf_read_view_factors` format) for a mesh of
N ≈ 300,000 boundary faces on a laptop with less than 10 GB of RAM. Use
ray-shooting Monte Carlo and enforce closure and reciprocity before writing.
The only output is the Nek file; no `ViewFactorResult` is returned.

## 2. Why the current code cannot do this

Every ray-shooting path builds dense N × N matrices. At N = 300,000 one
Float64 N × N matrix is 300,000² × 8 B = 720 GB.

| Location | Dense allocation |
|---|---|
| `src/Assembly.jl` `_compute_cpu_raytrace` | `F_raw = zeros(Float64, N, N)`. It is reused in place as `F_elem`. |
| `src/GPURayTraceKernels.jl:243` | `hits_out = KernelAbstractions.zeros(backend, FloatT, N, N)` |
| `src/Results.jl` `enforce_closure` | `copy(F_elem)`, plus `M`, `transpose(M)` and `M2` temporaries in every iteration |
| `src/Results.jl` `_aggregate` | Called on the dense `F_elem` |
| `src/NekExport.jl` `write_nekrs_view_factors` | Reads `result.F_elem` (dense) |

Two smaller per-row costs also matter at this size:

- `raytrace_element` (`src/RayTraceKernel.jl:278`) allocates
  `hits = zeros(Int, N)` for every row. At N = 300,000 that is 2.4 MB per row,
  about 720 GB of allocations over the whole run, plus an O(N) scan per row to
  find the nonzeros. Since at most `n_rays` entries are nonzero, an O(N) dense
  buffer is unnecessary.
- `row_rngs = [Random.seed!(copy(rng), rand(rng, UInt64)) for _ in 1:N]` keeps N
  RNG objects alive at once. This is fine for Xoshiro (32 B of state each) but
  large for MersenneTwister (several KB each). The streaming path stores the N
  `UInt64` seeds (2.4 MB) and builds each row's RNG when that row is traced.
  **Verify** that `Random.seed!(copy(rng), s)` fully determines the RNG state
  from `s` for the RNG types we support. If it does, creating the RNG late
  reproduces the current random streams exactly, which the equivalence test
  (T1) depends on.

## 3. Key properties the design relies on

1. **Row sparsity.** Element i's `n_rays` rays hit at most `min(n_rays, N)`
   distinct elements, so row i of the raw hit matrix has at most `n_rays`
   nonzeros.
2. **Reciprocity is a pairwise merge.** The current code sets
   `S_ij = ½ (c_ij A_i + c_ji A_j) / n_rays` for i < j, where `c_ij` is the
   number of i's rays whose first hit is the front face of j. It then sets
   `F_ij = S_ij / A_i` and `F_ji = S_ij / A_j`. Storing only `S_ij` for i < j
   is therefore enough to rebuild the whole matrix.
3. **The current `enforce_closure` iteration can be run on S alone.** The
   dense iteration (`src/Results.jl`) is:

   ```
   M = A .* F;  M = ½(M + Mᵀ);  F = M ./ A;  rows = Σⱼ F;  F ./= rows
   ```

   Let S be the symmetric matrix after the averaging step, and define
   `r_i = (Σ_j S_ij) / A_i`. The normalised matrix is then
   `F_ij = S_ij / (A_i r_i)`. The next iteration forms
   `A_i F_ij = S_ij / r_i` and averages it with its transpose:

   ```
   S_ij ← ½ S_ij (1/r_i + 1/r_j)
   ```

   So each iteration needs the stored upper triangle of S plus two O(N)
   vectors: `A`, and the row sums of S, which are accumulated from the upper
   triangle as `rowsum[p] += v; rowsum[q] += v`. The convergence checks map to:
   - row error: `max_i |r_i − 1|`
   - reciprocity error: `max_{i<j} |S_ij (1/r_i − 1/r_j)| / max_{i,j} (S_ij / r_i)`

   Both come from the same pass. The output is `F_ij = S_ij / (A_i r_i)` with
   the final `r`. In exact arithmetic this is the same algorithm as the dense
   `enforce_closure`. In floating point, summation order differs, so results
   agree to rounding but are not bitwise identical. This derivation is mine;
   test T1 checks it against the dense code.

   The diagonal is zero in the ray-shooting path (`F_raw[i,i] = 0.0`), so S
   holds no diagonal entries.

## 4. Proposed public API

The names below are proposals and do not exist yet.

```julia
write_nekrs_view_factors_streaming(path, mesh;
    n_rays             = 10_000,
    rng                = Random.default_rng(),
    nquad              = 4,          # element areas, as in the dense path
    obstruction_groups = Int[],
    workdir            = "<path>.vfwork",  # intermediate files
    block_rows         = 1024,       # rows per trace block / checkpoint
    ram_budget         = 4 * 2^30,   # bytes for in-RAM band buffers
    closure_iters      = 200,
    closure_tol        = 1e-12,
    tol                = 0.0,        # Nek write threshold, as in write_nekrs_view_factors
    max_visible_walls  = 10_000,
    max_walls          = 4_000_000,
    resume             = true,
    keep_workdir       = false,
    verbose            = true) -> Int   # N, like write_nekrs_view_factors

estimate_streaming_cost(mesh; n_rays, n_sample_rows = 1000, rng, ...) -> NamedTuple
```

Each stage is also a separate internal function, so stages can be rerun or
resumed one at a time:

```
_stream_trace!(workdir, mesh, ...)        # stage A
_stream_reciprocity!(workdir, ...)        # stage B
_stream_closure!(workdir, ...)            # stage C
_stream_write_nek(path, workdir, mesh, ...)  # stage D
```

Checks done before any tracing, so mistakes fail fast:

- The mesh is 3D (`mesh.mesh_dim == 2`), as ray-shooting requires.
- Every element has a Nek identity (`eg > 0`, `1 ≤ iface ≤ 6`), i.e. the mesh
  came from `load_re2`. This is the same check as `write_nekrs_view_factors`.
- `N ≤ max_walls`, otherwise warn, matching the existing writer.
- `n_rays ≤ typemax(UInt32)` (see the count type in §5.1).
- `N < 2^31` (column indices are stored as `Int32`).
- Enough free disk space for the worst-case trace files (§7). Warn only.

The existing `compute_view_factors`, `enforce_closure` and
`write_nekrs_view_factors` are not changed.

## 5. Stages

### Stage A: trace

For each row i (threaded over blocks of `block_rows` rows):

1. Build the row RNG from the stored seed `seeds[i]`, as in §2.
2. Run a sparse version of `raytrace_element`, with a proposed name like
   `raytrace_element_sparse`. It draws exactly the same random numbers in the
   same order as the existing function (`_sample_element`, then `cosine_dir`
   once per ray), so the hits are identical. Only the tally differs: append
   each hit `j` to a per-thread `Vector{Int32}` of capacity `n_rays`, then sort
   it and run-length encode it into `(j, c_ij)` pairs. This uses O(n_rays)
   memory and O(n_rays log n_rays) time per row, instead of O(N) for both.
3. Record `n_escaped` and `n_absorbed` for the verbose summary.

Element areas `A` (length N, computed by quadrature as in the dense path) and
the seeds are computed once and written to `workdir/meta.bin`.

**Block file format** (`workdir/trace/block_XXXXXX.bin`, little-endian):

```
magic::UInt32, version::UInt32, row_start::Int64, row_end::Int64
for each row i in row_start:row_end:
    nnz::Int32, n_escaped::Int32, n_absorbed::Int32
    nnz × (j::Int32, c::UInt32)
```

The count type is `UInt32`. `UInt16` would halve that field but limits
`n_rays` to 65,535; decide based on the `n_rays` values actually used.

**Checkpointing.** Each thread processes whole blocks, writes
`block_XXXXXX.bin.tmp`, then renames it to `block_XXXXXX.bin`. The rename is
the completion marker. With `resume=true`, blocks whose final file exists are
skipped. Because each row's RNG depends only on its seed, a resumed run gives
the same output bit for bit as an uninterrupted one. A run fingerprint (N,
`n_rays`, seed of the master RNG, a hash of the coords and element
connectivity) is stored in `meta.bin`. Resuming refuses to proceed if the
fingerprint does not match.

**Memory:** the scene BVH, mesh, `A`, the seeds, and a per-thread hit buffer
of `n_rays` Int32. The scene is about 5.4 million triangles at N = 300,000
Quad8 (18 triangles each), roughly 390 MB for the triangle soup. The BVH node
memory was not measured; the pilot (§6) measures it.

### Stage B: reciprocity merge to upper-triangle S

Goal: a CSR-like structure over i < j holding `S_ij`, stored as
`workdir/S/rowptr.bin` (Int64, N+1), `col.bin` (Int32) and `val.bin`
(Float64).

Each directed record `(i, j, c)` adds `½ c A_i / n_rays` to key
`(p, q) = (min(i,j), max(i,j))`. Each key receives one or two contributions.

Banded build, so random access stays in RAM:

1. **Count pass.** Scan all block files sequentially. For each record,
   increment `cnt[min(i,j)]` (an Int64 vector of length N). This gives an
   upper bound on row lengths, before duplicate keys are merged.
2. **Choose bands.** Pick contiguous ranges of upper rows `[a, b)` whose summed
   counts × 12 B fit in `ram_budget`.
3. **For each band:** scan all block files sequentially and keep only records
   with `min(i,j) ∈ [a, b)`. Scatter them into in-RAM `(q, value)` buffers at
   per-row offsets. Then, for each row, sort by `q`, sum duplicates, and append
   the compacted row to `col.bin` / `val.bin` and its end offset to
   `rowptr.bin`.

The trace files are read once per band, always sequentially. Total I/O is
(number of bands) × (trace size).

Rows of S are in increasing `p` with increasing `q` inside each row, so stage B
is deterministic whatever the thread count or band size.

The trace directory can be deleted after stage B succeeds (unless
`keep_workdir=true`). It is the largest intermediate.

### Stage C: closure on S

Memory-map `val.bin` (requires adding the `Mmap` standard library to
`[deps]`). Keep `rowptr`/`col` mapped read-only.

1. **Initial pass.** Compute `rowsum` from S, then `r = rowsum ./ A`.
2. **Each iteration** is one sequential read-write pass over the entries:
   - `v_new = ½ v (1/r_p + 1/r_q)`
   - accumulate `rowsum_new[p] += v_new` and `rowsum_new[q] += v_new`
   - track `max |S (1/r_p − 1/r_q)|` and `max S/r` for the reciprocity check
     (computed with the previous iteration's `r`, matching the order of the
     dense code)

   Then set `r = rowsum_new ./ A` and check convergence as in §3.3.

**Order of operations.** Mirror the dense loop exactly, including where
`row_err` and `rec_err` are measured and when the loop breaks, so the
iteration count matches the dense code on the same input. Write the dense
loop's sequence down step by step in the implementation PR and check it
against `src/Results.jl` line by line.

Store the final `r` in `workdir/S/r.bin`.

**Failure case.** If any `rowsum_i == 0` (an element none of whose rays hit a
front face, and which no other element's rays hit), `r_i = 0` and closure is
undefined. The dense `enforce_closure` would produce NaN/Inf here. The
streaming code instead raises an error naming the element indices, since a
closed enclosure should not have such rows. Possible causes: an open boundary
or too few rays on a tiny element.

Each pass costs about `nnz_upper × 12 B` of reads and `nnz_upper × 8 B` of
writes. If S fits in the page cache, passes run at memory speed; otherwise at
SSD speed. With up to 200 iterations this may dominate runtime when S is
much larger than RAM. The pilot gives the size needed to judge this.

### Stage D: write the Nek file

Row i of the output needs the upper entries `S_iq` (q > i) and the
lower entries `S_pi` (p < i), i.e. the transpose.

Banded:

1. Choose output bands `[a, b)` of rows whose full row lengths fit in
   `ram_budget`. Full row lengths come from one counting pass over `col.bin`.
2. **For each band:** scan S sequentially. Collect upper entries for rows
   `p ∈ [a, b)` and lower entries for every `q ∈ [a, b)`. Sort each output
   row by `j` ascending; the existing writer emits `j` ascending, and test T1
   needs the same order.
3. Write rows in order, in exactly the existing format
   (`src/NekExport.jl`):

   ```
   N
   i eg_i iface_i nvis_i
   j eg_j iface_j F_ij        (@printf "%d %d %d %.8e\n")
   ```

   with `F_ij = S_ij / (A_i r_i)`, keeping only `j ≠ i` with `F_ij > tol`.
   The header line holds the count *after* the `tol` filter, so each row is
   built in RAM before writing.

Keep the existing warning when the largest per-row visible count exceeds
`max_visible_walls`. After symmetrisation, a row's count is the size of the
union of "elements i hits" and "elements that hit i", which can exceed
`n_rays`.

Write to `path.tmp` and rename to `path` on success.

## 6. Pilot run (do this before the full run)

`estimate_streaming_cost` traces a seeded random sample of `n_sample_rows`
rows with `raytrace_element_sparse` and reports:

- the mean, maximum and 99th percentile of distinct hits per row
- the estimated directed nonzeros: `N × mean`
- bounds on upper-triangle S nonzeros: `[N × mean / 2, N × mean]`. The lower
  bound applies if every hit pair is hit in both directions, the upper if none
  are; a row sample cannot measure the overlap.
- disk estimates: trace (`N × mean × 8 B` plus headers), S (`nnz_upper × 12 B`),
  and Nek file (full-row nonzeros × an average line length measured from
  formatting the sampled rows)
- a lower bound on the Nek per-row visible count, compared with
  `max_visible_walls`
- measured seconds per row at the current thread count, and the extrapolated
  trace time `N × t_row`
- peak resident memory of the scene BVH after it is built

Run it with the `n_rays` intended for production. Then decide whether to
proceed, raise `tol`, coarsen the mesh, or change `n_rays`.

## 7. Size bounds at N = 300,000 (worst case, before the pilot)

These are upper bounds from §3.1, not predictions.

| `n_rays` | Max directed nonzeros | Trace files | Max S (upper) | Nek file (≈35 B/line) |
|---:|---:|---:|---:|---:|
| 1,000 | 3.0 × 10⁸ | ≈2.4 GB | ≈3.6 GB | ≈21 GB |
| 10,000 | 3.0 × 10⁹ | ≈24 GB | ≈36 GB | ≈210 GB |

The 35 B/line figure is an assumption about typical index widths. The pilot
replaces it with a measured value.

## 8. Tests

All tests go in `test/`, using the existing `test/tall_cavity.re2` fixture
(loaded with `load_re2`) where a Nek identity is needed.

| ID | Test | Pass criterion |
|---|---|---|
| T1 | Equivalence with the existing chain. Same mesh and RNG seed: `compute_view_factors(...; raytrace=true)` → `enforce_closure` → `write_nekrs_view_factors`, versus `write_nekrs_view_factors_streaming`. Parse both files. | Identical header lines, row structure and `(j, eg, iface)` columns. Values agree to a tight relative tolerance. Choose the tolerance after observing the first run's actual differences, and record the reason in the test. |
| T2 | Sparse tally. `raytrace_element_sparse` versus `raytrace_element` on the same RNG state. | Identical `(j, count)` sets and identical escaped/absorbed counts. |
| T3 | Resume. Interrupt after k blocks (by deleting later block files), then resume. | Output file is byte-identical to an uninterrupted run. |
| T4 | Band invariance. Run stages B–D with several `ram_budget` values that force 1, 2 and many bands. | Byte-identical output. |
| T5 | Thread invariance. Run with 1 and several threads. | Byte-identical output. |
| T6 | Sparse closure unit test. Random symmetric nonnegative S with no zero rows. Compare the stage C routine against the dense `enforce_closure` on the equivalent `F`. | Same iteration count; values agree to rounding. |
| T7 | Zero-row error. Mesh or synthetic S with an element of zero row sum. | Error names the element index. |
| T8 | Fingerprint guard. Resume with a different `n_rays` or mesh. | Refuses with a clear error. |
| T9 | Memory (manual, not in CI). A mesh of N ≈ 50,000 run with a 1 GB `ram_budget`; measure peak RSS with `/usr/bin/time -l` on macOS. | Peak RSS below the scene + budget + O(N) vectors estimate. Record the measurement in the PR. |

## 9. Docs

- New section in `docs/src/manual/performance.md` "Memory" replacing the
  "restrict the radiating set" advice for large Nek runs with the streaming
  path, including the pilot step.
- Docstrings for the two public functions, in the existing style
  (`write_nekrs_view_factors` is the model).
- Entry in `changelog.md`.

## 10. Out of scope / later stages

- **GPU trace (stage 2).** Replace the dense `hits_out` with a per-block
  `block_rows × n_rays` `Int32` array of hit indices (0 for escape or
  absorb), sorted and run-length encoded on the host into the same block file
  format. Stages B–D are unchanged. Do this only if the pilot shows CPU trace
  time is too long.
- **Quadrature and pair-area MC.** The same S-based stages B–D would work
  (their loops already produce `raw_ij` once per pair i < j), but they are
  O(N²) in compute, which is impractical at N = 300,000 regardless of memory.
- **Binary Nek output.** The ASCII format is fixed by `vf_read_view_factors`.

## 11. Risks and open questions

1. **Size depends on the geometry.** If the pilot shows far more nonzeros
   than the disk can hold, the options are a larger `tol`, fewer rays, or a
   coarser mesh. None of these is free: `tol` breaks the exact closure that
   `enforce_closure` just achieved, unless the pruning is done *before*
   stage C. Decide this after seeing pilot numbers.
2. **NekRS side (not verified).** Whether `vf_read_view_factors` can read and
   hold a file of this size, and how its memory is distributed across ranks,
   is outside this package. Check before the full run.
3. **Monte Carlo noise.** With N = 300,000 and 10,000 rays per element, most
   visible pairs get zero or one hit, so many small view factors are missing
   and the rest are noisy. Closure scaling is multiplicative, so unsampled
   pairs stay zero. This is a property of ray-shooting at this resolution,
   not of streaming, but it affects whether the Nek result is accurate enough.
4. **RNG reproduction.** The §2 assumption about `Random.seed!` must be
   checked; if it fails, T1 can only compare statistically, not to rounding.
5. **Closure runtime when S exceeds RAM.** Up to 200 full passes over S on
   disk. The pilot's S estimate shows whether this matters.
6. **Open inputs from the user:** the production `n_rays`, and available
   free disk space on the laptop.

## 12. Order of work

1. New branch from `main` (e.g. `streaming-raytrace`).
2. `raytrace_element_sparse` + T2.
3. `estimate_streaming_cost` (pilot). Run it on the target mesh and review
   numbers with the user before continuing.
4. Stage A with checkpointing + T3, T8.
5. Stage B + T4 (band invariance for B alone).
6. Stage C + T6, T7.
7. Stage D, then the public function + T1, T4, T5.
8. T9 memory measurement; docs; changelog.
