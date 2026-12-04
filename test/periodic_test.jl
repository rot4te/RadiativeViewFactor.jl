# test/periodic_test.jl
#
# Translational periodic boundaries for the ray-shooting kernel
# (Periodic.jl, `compute_view_factors(...; method=:raytrace,
# periodic_pairs=...)`).

# Square duct [0,1]² × [0,L]: four diffuse walls ("x0", "x1", "y0", "y1")
# and two caps ("z0", "zL"), every face meshed n × n with Quad4 and wound
# so its normal points into the duct. `cap_n` changes the zL cap's
# resolution; `bump` lifts one interior zL node off its plane.
function _duct_mesh(; L::Float64 = 1.0, n::Int = 4, cap_n::Int = n,
                    bump::Float64 = 0.0)
    pts   = NTuple{3,Float64}[]
    elems = SurfaceElement[]
    names = Dict(1=>"x0", 2=>"x1", 3=>"y0", 4=>"y1", 5=>"z0", 6=>"zL")
    centre = SVector(0.5, 0.5, L/2)
    # face spanned by origin o and edge vectors u, v, split m × m
    function face!(g, o, u, v, m)
        base = length(pts)
        idx(i, j) = base + i*(m+1) + j + 1
        for i in 0:m, j in 0:m
            push!(pts, Tuple(o .+ (i/m) .* u .+ (j/m) .* v))
        end
        for i in 0:m-1, j in 0:m-1
            q = [idx(i,j), idx(i+1,j), idx(i+1,j+1), idx(i,j+1)]
            p(k) = SVector(pts[k])
            nrm = cross(p(q[2]) - p(q[1]), p(q[4]) - p(q[1]))
            c   = sum(p, q) / 4
            dot(nrm, centre - c) > 0 || reverse!(q)
            push!(elems, SurfaceElement(q, g, :quad4))
        end
    end
    face!(1, (0.,0.,0.), (0.,1.,0.), (0.,0.,L), n)
    face!(2, (1.,0.,0.), (0.,1.,0.), (0.,0.,L), n)
    face!(3, (0.,0.,0.), (1.,0.,0.), (0.,0.,L), n)
    face!(4, (0.,1.,0.), (1.,0.,0.), (0.,0.,L), n)
    face!(5, (0.,0.,0.), (1.,0.,0.), (0.,1.,0.), n)
    zl0 = length(pts)
    face!(6, (0.,0.,L),  (1.,0.,0.), (0.,1.,0.), cap_n)
    coords = Matrix{Float64}(undef, 3, length(pts))
    for (k, q) in enumerate(pts); coords[:, k] .= q; end
    # interior node (i = j = 1) of the zL cap
    bump != 0 && (coords[3, zl0 + (cap_n+1) + 2] += bump)
    group_elems = Dict(g => [i for (i, e) in enumerate(elems) if e.group == g]
                       for g in 1:6)
    soups = RadiativeViewFactor.MeshIO._build_group_obs_soups(
        coords, elems, group_elems, 2)
    return MeshData(coords, elems, names, group_elems, soups, 2)
end

@testset "Periodic boundaries" begin

    @testset "find_periodic_candidates (T11)" begin
        mesh = _duct_mesh(L = 2.0)
        cands = find_periodic_candidates(mesh)
        # geometry alone cannot tell walls from periodic caps: opposite
        # walls of a square duct also match under a translation
        got = Dict((c.name_a, c.name_b) => c.translation for c in cands)
        @test Set(keys(got)) ==
              Set([("x0","x1"), ("y0","y1"), ("z0","zL")])
        @test got[("z0","zL")] ≈ SVector(0.0, 0.0, 2.0)
        @test got[("x0","x1")] ≈ SVector(1.0, 0.0, 0.0)
        @test all(c -> c.n_faces == 16, cands)
    end

    @testset "periodic pair checks (T11)" begin
        P = RadiativeViewFactor.Periodic
        mesh = _duct_mesh(L = 2.0)
        prs = P._resolve_periodic_pairs(mesh, [("z0", "zL")])
        @test length(prs) == 1
        @test (prs[1].a, prs[1].b) == (5, 6)
        @test prs[1].t ≈ SVector(0.0, 0.0, 2.0)
        @test P._resolve_periodic_pairs(mesh, [(5, 6)])[1].t ≈ prs[1].t
        @test isempty(P._resolve_periodic_pairs(mesh, Tuple[]))

        err(f) = try f(); "" catch e; sprint(showerror, e) end
        @test occursin("no group named",
            err(() -> P._resolve_periodic_pairs(mesh, [("z0", "nope")])))
        @test occursin("paired with itself",
            err(() -> P._resolve_periodic_pairs(mesh, [("z0", "z0")])))
        @test occursin("more than one pair",
            err(() -> P._resolve_periodic_pairs(mesh,
                          [("z0", "zL"), ("zL", "x0")])))
        @test occursin("not parallel",
            err(() -> P._resolve_periodic_pairs(mesh, [("x0", "y0")])))
        m3 = _duct_mesh(L = 2.0, cap_n = 3)
        @test occursin("has 16 faces but",
            err(() -> P._resolve_periodic_pairs(m3, [("z0", "zL")])))
        mb = _duct_mesh(L = 2.0, bump = 0.1)
        @test occursin("not planar",
            err(() -> P._resolve_periodic_pairs(mb, [("z0", "zL")])))
        @test !any(c -> "zL" in (c.name_a, c.name_b),
                   find_periodic_candidates(mb))
        dup = MeshData(mesh.coords, mesh.surface_elems,
                       merge(mesh.group_tags, Dict(2 => "x0")),
                       mesh.group_elems, mesh.group_tri_soup, 2)
        @test occursin("not unique",
            err(() -> P._resolve_periodic_pairs(dup, [("x0", "zL")])))
        # a's second face finds only an already-used partner in its cell
        p = SVector(0.0, 0.0, 0.0); t = SVector(0.0, 0.0, 1.0)
        @test P._match_faces([p, p], [p + t, p + t + SVector(5.0, 0, 0)],
                             t, 1e-6) == 2
    end

    @testset "periodic duct matches the infinite duct (T10)" begin
        # With periodic caps a finite duct is the infinite one, whose
        # wall-to-wall view factors follow from Hottel's crossed strings:
        # adjacent (1 + 1 - √2)/2, opposite √2 - 1. L = 0.5 is shorter than
        # the cross-section, so most rays cross the caps, many several times.
        mesh = _duct_mesh(L = 0.5, n = 4)
        r = compute_view_factors(mesh; method = :raytrace, n_rays = 40_000,
                                  rng = Xoshiro(11), verbose = false,
                                  periodic_pairs = [("z0", "zL")])
        Fg  = r.F_group
        tag = Dict(n => findfirst(==(n), r.group_names) for n in
                   ("x0", "x1", "y0", "y1", "z0", "zL"))
        adj = 1 - sqrt(2)/2
        opp = sqrt(2) - 1
        for (a, b) in [("x0","y0"), ("x0","y1"), ("x1","y0"), ("y1","x1")]
            @test isapprox(Fg[tag[a], tag[b]], adj; atol = 3e-3)
        end
        @test isapprox(Fg[tag["x0"], tag["x1"]], opp; atol = 3e-3)
        @test isapprox(Fg[tag["y0"], tag["y1"]], opp; atol = 3e-3)

        # caps neither emit nor absorb
        caps  = vcat(mesh.group_elems[5], mesh.group_elems[6])
        walls = setdiff(1:length(mesh.surface_elems), caps)
        @test all(iszero, r.F_elem[caps, :])
        @test all(iszero, r.F_elem[:, caps])
        # closed enclosure: walls' rows sum to 1 up to MC noise, and no
        # wall can see itself even through the caps
        @test all(x -> isapprox(x, 1.0; atol = 0.02),
                  vec(sum(r.F_elem[walls, :], dims = 2)))
        @test all(iszero, [r.F_elem[i, i] for i in walls])
        @test check_reciprocity(r)

        # closure leaves the cap rows at zero, closes the walls exactly
        rc = enforce_closure(r, mesh; verbose = false)
        @test all(iszero, rc.F_elem[caps, :])
        @test all(iszero, rc.F_elem[:, caps])
        @test maximum(abs.(vec(sum(rc.F_elem[walls, :], dims = 2)) .- 1)) <
              1e-10
    end

    @testset "translation invariance along the duct" begin
        # Periodicity makes every z-row of wall elements equivalent, so the
        # view factor from x0's bottom row to x1's top row must equal the
        # one from x0's top row to x1's bottom row (both are one row apart
        # across the cap). Without periodic caps these differ.
        mesh = _duct_mesh(L = 0.5, n = 4)
        r = compute_view_factors(mesh; method = :raytrace, n_rays = 40_000,
                                  rng = Xoshiro(12), verbose = false,
                                  periodic_pairs = [("z0", "zL")])
        x0 = mesh.group_elems[1]; x1 = mesh.group_elems[2]
        # elements are laid out i (along y) outer, j (along z) inner
        row(ids, j) = ids[[i*4 + j + 1 for i in 0:3]]
        f(a, b) = sum(r.F_elem[a, b]) / length(a)
        @test isapprox(f(row(x0, 0), row(x1, 3)), f(row(x0, 3), row(x1, 0));
                       atol = 3e-3)
        @test isapprox(f(row(x0, 0), row(x1, 1)), f(row(x0, 0), row(x1, 3));
                       atol = 3e-3)
    end

    @testset "caps as blocker-only geometry, verbose report, hop limit" begin
        RTK  = RadiativeViewFactor.RayTraceKernel
        mesh = _duct_mesh(L = 0.5, n = 4)
        pp   = [("z0", "zL")]
        full = compute_view_factors(mesh; n_rays = 2000, rng = Xoshiro(3),
                                    periodic_pairs = pp)
        # caps restricted out of the radiating set: the scene takes them
        # from group_tri_soup. Walls are elements 1:64 in both, and get the
        # same per-row RNG seeds, so their rows must not change.
        sub, out = capture_stdout() do
            compute_view_factors(mesh; n_rays = 2000, rng = Xoshiro(3),
                                 periodic_pairs = pp,
                                 radiating_groups = [1, 2, 3, 4],
                                 verbose = true)
        end
        @test occursin("Periodic pair: z0 -> zL", out)
        @test sub.F_elem == full.F_elem[1:64, 1:64]

        prs   = RadiativeViewFactor.Periodic._resolve_periodic_pairs(mesh, pp)
        walls = mesh.surface_elems[1:64]
        @test_throws ErrorException RTK.build_scene_bvh(mesh.coords, walls,
            Dict{Int,Array{Float64,3}}(), Int[]; periodic = prs)
        # with no periodic moves allowed, every ray reaching a cap escapes
        sc0 = RTK.build_scene_bvh(mesh.coords, mesh.surface_elems,
                                  mesh.group_tri_soup, Int[];
                                  periodic = prs, max_hops = 0)
        hits, ne, na = RTK.raytrace_element(mesh.coords, walls[1], 1, sc0,
                                            2000, 96, Xoshiro(4))
        @test ne > 0 && na == 0
        @test sum(hits) + ne == 2000
    end

    @testset "argument validation" begin
        mesh = _duct_mesh()
        @test_throws ErrorException compute_view_factors(mesh;
            method=:quadrature,
            periodic_pairs = [("z0", "zL")], verbose = false)
        @test_throws ErrorException compute_view_factors(mesh;
            method = :raytrace, n_rays = 10,
            periodic_pairs = [("z0", "x0")], verbose = false)
    end
end
