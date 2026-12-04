# test/mesh_test.jl

@testset "load_mesh: 1st & 2nd order + group fallback" begin
  import Gmsh: gmsh

  # Build a single unit square plate, mesh at a given element order, write .msh
  function make_plate_msh(path::String, order::Int; physical::Bool=true)
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.option.setNumber("Mesh.RecombineAll", 0)
    gmsh.model.add("plate")
    gmsh.model.geo.addPoint(0, 0, 0, 0.5, 1)
    gmsh.model.geo.addPoint(1, 0, 0, 0.5, 2)
    gmsh.model.geo.addPoint(1, 1, 0, 0.5, 3)
    gmsh.model.geo.addPoint(0, 1, 0, 0.5, 4)
    for (i, (a, b)) in enumerate([(1, 2), (2, 3), (3, 4), (4, 1)])
      gmsh.model.geo.addLine(a, b, i)
    end
    gmsh.model.geo.addCurveLoop([1, 2, 3, 4], 1)
    gmsh.model.geo.addPlaneSurface([1], 1)
    gmsh.model.geo.synchronize()
    if physical
      ptag = gmsh.model.addPhysicalGroup(2, [1])
      gmsh.model.setPhysicalName(2, ptag, "plate")
    end
    gmsh.option.setNumber("Mesh.ElementOrder", order)
    gmsh.model.mesh.generate(2)
    gmsh.write(path)
    gmsh.finalize()
  end

  # Order 1 → linear elements (Tri3/Quad4)
  f1 = tempname() * ".msh"
  make_plate_msh(f1, 1)
  m1 = load_mesh(f1; verbose=false)
  @test !isempty(m1.surface_elems)
  @test all(e -> e.family in (:tri3, :quad4), m1.surface_elems)
  A1 = sum(element_pair_view_factor(m1.coords, e, e, 4, nothing)[2]
           for e in m1.surface_elems)
  @test isapprox(A1, 1.0; atol=1e-9)   # total plate area

  # Order 2 → quadratic elements (Tri6/Quad8)
  f2 = tempname() * ".msh"
  make_plate_msh(f2, 2)
  m2 = load_mesh(f2; verbose=false)
  @test all(e -> e.family in (:tri, :quad), m2.surface_elems)
  A2 = sum(element_pair_view_factor(m2.coords, e, e, 4, nothing)[2]
           for e in m2.surface_elems)
  @test isapprox(A2, 1.0; atol=1e-9)

  # Group fallback: a mesh with no physical groups gets a synthetic "default"
  f3 = tempname() * ".msh"
  make_plate_msh(f3, 1; physical=false)
  m3 = load_mesh(f3; verbose=false)
  @test !isempty(m3.surface_elems)
  @test collect(values(m3.group_tags)) == ["default"]

  foreach(rm, (f1, f2, f3))
end

# ---------------------------------------------------------------------------
@testset "Unstructured surface mesh end-to-end view factors" begin
  import Gmsh: gmsh

  # Two coaxial unit-square plates a distance 1 apart, each discretized with
  # Gmsh's DEFAULT (unstructured) triangulation — no transfinite/structured
  # meshing. Physical groups "bottom" and "top". Analytic F(bottom→top) for
  # two directly-opposed unit squares at separation 1 is ≈ 0.19982.
  function make_two_plates_msh(path::String, order::Int, h::Float64)
    gmsh.initialize()
    gmsh.option.setNumber("General.Verbosity", 0)
    gmsh.option.setNumber("Mesh.RecombineAll", 0)
    gmsh.model.add("plates")
    # Bottom plate (z=0)
    gmsh.model.geo.addPoint(0, 0, 0, h, 1);
    gmsh.model.geo.addPoint(1, 0, 0, h, 2)
    gmsh.model.geo.addPoint(1, 1, 0, h, 3);
    gmsh.model.geo.addPoint(0, 1, 0, h, 4)
    for (i, (a, b)) in enumerate([(1, 2), (2, 3), (3, 4), (4, 1)])
      ;
      gmsh.model.geo.addLine(a, b, i);
    end
    gmsh.model.geo.addCurveLoop([1, 2, 3, 4], 1);
    gmsh.model.geo.addPlaneSurface([1], 1)
    # Top plate (z=1). Wind the loop clockwise (viewed from +z) so its
    # outward normal points DOWN (-z), i.e. toward the bottom plate.
    gmsh.model.geo.addPoint(0, 0, 1, h, 5);
    gmsh.model.geo.addPoint(1, 0, 1, h, 6)
    gmsh.model.geo.addPoint(1, 1, 1, h, 7);
    gmsh.model.geo.addPoint(0, 1, 1, h, 8)
    for (i, (a, b)) in enumerate([(5, 6), (6, 7), (7, 8), (8, 5)])
      ;
      gmsh.model.geo.addLine(a, b, i+4);
    end
    gmsh.model.geo.addCurveLoop([-8, -7, -6, -5], 2);
    gmsh.model.geo.addPlaneSurface([2], 2)
    gmsh.model.geo.synchronize()
    gmsh.model.setPhysicalName(2, gmsh.model.addPhysicalGroup(2, [1]), "bottom")
    gmsh.model.setPhysicalName(2, gmsh.model.addPhysicalGroup(2, [2]), "top")
    gmsh.option.setNumber("Mesh.ElementOrder", order)
    gmsh.model.mesh.generate(2)
    gmsh.write(path)
    gmsh.finalize()
  end

  analytic = 0.19982

  # First-order unstructured triangle mesh (Tri3)
  f1 = tempname() * ".msh"
  make_two_plates_msh(f1, 1, 0.2)
  m1 = load_mesh(f1; verbose=false)
  @test all(e -> e.family === :tri3, m1.surface_elems)   # genuinely unstructured tris
  @test length(m1.group_tags) == 2
  r1 = compute_view_factors(m1; method=:quadrature, nquad=4, verbose=false)
  b = findfirst(==("bottom"), r1.group_names)
  t = findfirst(==("top"), r1.group_names)
  @test isapprox(r1.F_group[b, t], analytic; atol=5e-3)
  @test check_reciprocity(r1)

  # Second-order unstructured triangle mesh (Tri6) — cross-order agreement
  f2 = tempname() * ".msh"
  make_two_plates_msh(f2, 2, 0.2)
  m2 = load_mesh(f2; verbose=false)
  @test all(e -> e.family === :tri, m2.surface_elems)
  r2 = compute_view_factors(m2; method=:quadrature, nquad=4, verbose=false)
  b2 = findfirst(==("bottom"), r2.group_names)
  t2 = findfirst(==("top"), r2.group_names)
  @test isapprox(r2.F_group[b2, t2], analytic; atol=5e-3)

  foreach(rm, (f1, f2))
end

# ---------------------------------------------------------------------------
# Regression: reversing the normal of a 2nd-order element must permute its
# mid-side nodes to follow the new corner order. Swapping corners alone leaves
# mid-side nodes attached to the wrong edges, which silently corrupts the
# isoparametric map: areas come out wrong and view factors are ~10x too small.
# ---------------------------------------------------------------------------
@testset "reverse_normals preserves 2nd-order element geometry" begin
  rev! = RadiativeViewFactor.MeshIO._reverse_all_normals!

  # Quad8 unit square: corners 1-4 CCW, mid-sides 5=(1,2) 6=(2,3) 7=(3,4) 8=(4,1)
  qcoords = [0.0 1.0 1.0 0.0 0.5 1.0 0.5 0.0;
             0.0 0.0 1.0 1.0 0.0 0.5 1.0 0.5;
             0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]
  qel = [SurfaceElement(collect(1:8), 1, :quad)]
  rev!(qel, 2)
  n = qel[1].nodes
  # every mid-side node must still sit at the midpoint of its own edge
  for k in 1:4
    c1 = qcoords[:, n[k]]
    c2 = qcoords[:, n[mod1(k + 1, 4)]]
    mid = qcoords[:, n[4 + k]]
    @test isapprox(mid, (c1 + c2) / 2; atol=1e-14)
  end
  # winding is reversed, so the right-hand-rule normal flips
  a = qcoords[:, n[2]] - qcoords[:, n[1]]
  b = qcoords[:, n[4]] - qcoords[:, n[1]]
  @test cross(a, b)[3] < 0

  # area must be unchanged by the reversal
  area(el) = begin
    s = 0.0
    gp = (-sqrt(3 / 5), 0.0, sqrt(3 / 5)); gw = (5 / 9, 8 / 9, 5 / 9)
    for i in 1:3, j in 1:3
      _, J = quad8_normal_and_area_element(qcoords, el.nodes, gp[i], gp[j])
      s += gw[i] * gw[j] * J
    end
    s
  end
  @test isapprox(area(qel[1]), 1.0; atol=1e-12)

  # Tri6: corners 1-3, mid-sides 4=(1,2) 5=(2,3) 6=(3,1)
  tcoords = [0.0 1.0 0.0 0.5 0.5 0.0;
             0.0 0.0 1.0 0.0 0.5 0.5;
             0.0 0.0 0.0 0.0 0.0 0.0]
  tel = [SurfaceElement(collect(1:6), 1, :tri)]
  rev!(tel, 2)
  tn = tel[1].nodes
  for k in 1:3
    c1 = tcoords[:, tn[k]]
    c2 = tcoords[:, tn[mod1(k + 1, 3)]]
    mid = tcoords[:, tn[3 + k]]
    @test isapprox(mid, (c1 + c2) / 2; atol=1e-14)
  end
end

@testset "reverse_group_normals flips only the requested groups" begin
  # Two coplanar Quad4 elements, different groups, identical winding.
  coords = [0.0 1 1 0  2 3 3 2;
            0.0 0 1 1  0 0 1 1;
            0.0 0 0 0  0 0 0 0]
  elems  = [SurfaceElement([1,2,3,4], 1, :quad4), SurfaceElement([5,6,7,8], 2, :quad4)]
  mesh   = MeshData(coords, elems, Dict(1=>"a",2=>"b"), Dict(1=>[1],2=>[2]),
                    Dict{Int,Array{Float64,3}}(), 2)

  normal(el) = RadiativeViewFactor.Geometry.quad4_normal_and_area_element(
      coords, el.nodes, 0.0, 0.0)[1]
  n1_before, n2_before = normal(elems[1]), normal(elems[2])
  @test n1_before == n2_before   # same winding -> same normal, before any flip

  flipped = reverse_group_normals(mesh, 2)   # single Integer tag, not a collection
  @test normal(flipped.surface_elems[1]) == n1_before          # group 1 untouched
  @test isapprox(normal(flipped.surface_elems[2]), -n2_before) # group 2 flipped
  @test flipped.coords === mesh.coords                          # geometry unchanged, only winding
  @test elems[1].nodes == [1,2,3,4]                             # original mesh untouched (returns a new MeshData)

  # A collection of tags also works, and flipping twice is an involution.
  flipped_both = reverse_group_normals(mesh, [1, 2])
  @test isapprox(normal(flipped_both.surface_elems[1]), -n1_before)
  @test isapprox(normal(flipped_both.surface_elems[2]), -n2_before)
  back = reverse_group_normals(flipped_both, [1, 2])
  @test normal(back.surface_elems[1]) == n1_before
  @test normal(back.surface_elems[2]) == n2_before
end
