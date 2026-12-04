# test/streaming_test.jl
#
# Streaming ray-shooting view factors (Streaming.jl): the pilot
# (estimate_streaming_cost) and the in-RAM writer
# (write_nekrs_view_factors_streaming), each checked against the dense path.

# Parse a Nek view-factor file into its first line, row header lines, and
# ((j, eg, iface), F) entries.
function _parse_nek(f)
    L = readlines(f)
    heads = String[]
    ent   = Tuple{NTuple{3,Int},Float64}[]
    k = 2
    while k <= length(L)
        push!(heads, L[k])
        n = parse(Int, split(L[k])[4])
        for l in L[k+1:k+n]
            a = split(l)
            push!(ent, ((parse(Int, a[1]), parse(Int, a[2]),
                         parse(Int, a[3])), parse(Float64, a[4])))
        end
        k += n + 1
    end
    return L[1], heads, ent
end

# Dense chain and streaming writer on the same inputs; their files must
# have identical structure and values equal to the printed precision.
# `%.8e` prints 9 significant digits, so one unit in the last digit is at
# most 1e-8 relative; closure summation order can flip that digit
# (measured 2026-12-04 on tall_cavity.re2, n_rays = 2000: 1 of 1,078,134
# values, relative difference 1.9e-9).
function _check_stream_matches_dense(mesh, n_rays, seed; kw...)
    d  = mktempdir()
    fd = joinpath(d, "dense.dat"); fs = joinpath(d, "stream.dat")
    r  = compute_view_factors(mesh; method = :raytrace, n_rays = n_rays,
                              rng = Xoshiro(seed), verbose = false, kw...)
    write_nekrs_view_factors(fd, enforce_closure(r, mesh; verbose = false),
                             mesh; verbose = false)
    Nw = write_nekrs_view_factors_streaming(fs, mesh; n_rays = n_rays,
                                            rng = Xoshiro(seed),
                                            verbose = false, kw...)
    n1, h1, e1 = _parse_nek(fd)
    n2, h2, e2 = _parse_nek(fs)
    @test Nw == length(mesh.surface_elems)
    @test n1 == n2
    @test h1 == h2
    @test first.(e1) == first.(e2)
    @test all(isapprox(a[2], b[2]; rtol = 1e-8) for (a, b) in zip(e1, e2))
    @test !isfile(fs * ".tmp")
    return h2
end

@testset "Streaming view factors" begin

    @testset "pilot estimates match an actual run" begin
        path = joinpath(@__DIR__, "tall_cavity.re2")
        m = load_re2(path; verbose = false)
        n_rays = 500
        est = estimate_streaming_cost(m; n_rays = n_rays,
                                      n_sample_rows = 400,
                                      rng = Xoshiro(5), verbose = false)
        r = compute_view_factors(m; method = :raytrace, n_rays = n_rays,
                                 rng = Xoshiro(6), verbose = false)
        F = r.F_elem; N = size(F, 1)
        upper = count(F[i, j] > 0 for i in 1:N for j in i+1:N)
        f = joinpath(mktempdir(), "vf.dat")
        write_nekrs_view_factors(f, r, m; verbose = false)
        # measured 2026-12-04 at n_rays = 2000: both within 0.3 %. The
        # 3 % tolerance leaves room for sampling error at fewer rays.
        @test isapprox(est.upper_nnz, upper; rtol = 0.03)
        @test isapprox(est.nek_bytes, filesize(f); rtol = 0.03)
        @test est.N == est.n_sources == N
        @test est.escaped_fraction == 0 && est.self_hit_rows == 0
        @test 0 <= est.reverse_fraction <= 1
    end

    @testset "pilot with periodic caps" begin
        mesh = _duct_mesh(L = 0.5, n = 4)
        est, out = capture_stdout() do
            estimate_streaming_cost(mesh; n_rays = 200, n_sample_rows = 10,
                                    rng = Xoshiro(1), verbose = true,
                                    periodic_pairs = [("z0", "zL")])
        end
        @test occursin("Pilot (10 of 64 source rows, 32 periodic)", out)
        @test est.N == 96
        @test est.n_sources == 64          # caps are not ray sources
        @test est.escaped_fraction == 0
        @test est.hits_max <= 64 - 16      # never a cap, never own wall
    end

    @testset "streaming writer matches the dense chain (T1)" begin
        m = load_re2(joinpath(@__DIR__, "tall_cavity.re2"); verbose = false)
        _check_stream_matches_dense(m, 500, 7)
    end

    @testset "streaming writer with periodic caps (T1)" begin
        d = _duct_mesh(L = 0.5, n = 4)
        # give every face a Nek identity so the writers accept it
        el = [SurfaceElement(e.nodes, e.group, e.family, k, 1)
              for (k, e) in enumerate(d.surface_elems)]
        mesh = MeshData(d.coords, el, d.group_tags, d.group_elems,
                        d.group_tri_soup, 2)
        heads = _check_stream_matches_dense(mesh, 2000, 8;
                    periodic_pairs = [("z0", "zL")])
        caps = Set(vcat(mesh.group_elems[5], mesh.group_elems[6]))
        for h in heads
            i, _, _, nvis = parse.(Int, split(h))
            @test (nvis == 0) == (i in caps)
        end
    end

    @testset "sparse closure matches enforce_closure (T6)" begin
        SM = RadiativeViewFactor.Streaming
        # stage B: row 1 hits itself 3 times (a periodic self-image) and
        # element 2 4 times; row 2 hits element 1 5 times; 10 rays, A=[2,3]
        rp, cl, vl = SM._upper_from_hits([Int32[1, 2], Int32[1]],
                                         [UInt32[3, 4], UInt32[5]],
                                         [2.0, 3.0], 10)
        @test rp == [1, 3, 3] && cl == [1, 2]
        @test vl ≈ [0.3 * 2.0, 0.5 * (0.4 * 2.0 + 0.5 * 3.0)]
        rng = Xoshiro(3)
        N = 12
        S = zeros(N, N)
        for i in 1:N, j in i+1:N
            rand(rng) < 0.6 && (S[i, j] = S[j, i] = rand(rng))
        end
        S[3, 3] = 0.2                       # a diagonal entry
        A = 0.5 .+ rand(rng, N)
        # raw S is far from closed, so this takes many iterations
        rowptr = Int64[1]; col = Int32[]; val = Float64[]
        for p in 1:N
            for q in p:N
                S[p, q] != 0 && (push!(col, q); push!(val, S[p, q]))
            end
            push!(rowptr, length(col) + 1)
        end
        for iters in (1, 5, 200)
            v = copy(val)
            r, re, ce, nit = SM._sparse_closure!(rowptr, col, v, A;
                                                 iters = iters)
            Fs = zeros(N, N)
            for p in 1:N, t in rowptr[p]:rowptr[p+1]-1
                q = col[t]
                Fs[p, q] = (v[t] / A[p]) / r[p]
                Fs[q, p] = (v[t] / A[q]) / r[q]
            end
            res = RadiativeViewFactor.Results.ViewFactorResult(
                S ./ A, A, zeros(1, 1), [1.0], [1], ["g"])
            mesh = MeshData(zeros(3, 0), SurfaceElement[],
                            Dict(1 => "g"), Dict(1 => collect(1:N)),
                            Dict{Int,Array{Float64,3}}(), 2)
            Fd = enforce_closure(res, mesh; iters = iters,
                                 verbose = false).F_elem
            @test nit == iters || iters == 200
            @test isapprox(Fs, Fd; rtol = 1e-12)
        end
    end

    @testset "face that exchanges nothing is an error (T7)" begin
        # two unit squares facing away from each other: every ray escapes
        coords = [0.0 1 1 0  0 1 1 0;
                  0.0 0 1 1  0 0 1 1;
                  0.0 0 0 0  1 1 1 1]
        el = [SurfaceElement([1,4,3,2], 1, :quad4, 1, 1),   # faces -z
              SurfaceElement([5,6,7,8], 2, :quad4, 2, 1)]   # faces +z
        mesh = MeshData(coords, el, Dict(1 => "a", 2 => "b"),
                        Dict(1 => [1], 2 => [2]),
                        Dict{Int,Array{Float64,3}}(), 2)
        f = joinpath(mktempdir(), "vf.dat")
        msg = try
            write_nekrs_view_factors_streaming(f, mesh; n_rays = 100,
                rng = Xoshiro(1), verbose = false)
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("exchange nothing", msg)
        @test occursin("[1, 2]", msg)
        @test !isfile(f)
    end
end
