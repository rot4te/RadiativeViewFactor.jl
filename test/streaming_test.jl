# test/streaming_test.jl
#
# Streaming ray-shooting view factors (Streaming.jl). So far: the pilot,
# estimate_streaming_cost, checked against a real dense run and Nek file.

@testset "Streaming view factors" begin

    @testset "pilot estimates match an actual run" begin
        path = joinpath(@__DIR__, "tall_cavity.re2")
        m = load_re2(path; verbose = false)
        n_rays = 500
        est = estimate_streaming_cost(m; n_rays = n_rays,
                                      n_sample_rows = 400,
                                      rng = Xoshiro(5), verbose = false)
        r = compute_view_factors(m; raytrace = true, n_rays = n_rays,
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
        est = estimate_streaming_cost(mesh; n_rays = 200,
                                      n_sample_rows = 10,
                                      rng = Xoshiro(1), verbose = false,
                                      periodic_pairs = [("z0", "zL")])
        @test est.N == 96
        @test est.n_sources == 64          # caps are not ray sources
        @test est.escaped_fraction == 0
        @test est.hits_max <= 64 - 16      # never a cap, never own wall
    end
end
