# src/RadiativeViewFactor.jl
module RadiativeViewFactor

using LinearAlgebra
using StaticArrays
using SparseArrays
using KernelAbstractions

include("MeshIO.jl")
include("Quadrature.jl")
include("Geometry.jl")
include("ElementBounds.jl")  # conservative per-element sphere + normal cone
include("BVH.jl")
include("RayCast.jl")
include("ViewFactorKernel.jl")
include("DuffyKernel.jl")   # Duffy transformation for vertex/edge-sharing pairs
include("MCKernel.jl")      # CPU Monte Carlo integrator (pair-area sampling)
include("Periodic.jl")       # translational periodic boundaries
include("RayTraceKernel.jl") # CPU Monte Carlo integrator (ray-shooting)
include("Results.jl")       # ViewFactorResult, _aggregate — no upstream deps
include("NekExport.jl")     # write_nekrs_view_factors — depends on MeshIO + Results
include("Streaming.jl")      # sparse streaming ray shooting (pilot so far)
include("GPUBVH.jl")
include("GPUKernels.jl")
include("GPUMCKernels.jl")       # GPU Monte Carlo kernel (pair-area sampling)
include("GPURayTraceKernels.jl") # GPU Monte Carlo kernel (ray-shooting)
include("GPUDuffyKernels.jl")     # GPU Duffy transformation (singular / near-pair patch)
include("Assembly.jl")      # imports Results; defines register_gpu_hook!
include("GPUAssembly.jl")   # imports Results + Assembly.register_gpu_hook!;
                             # calls register_gpu_hook!(compute_view_factors_gpu)

using .MeshIO:    load_mesh, load_re2, load_vtu, MeshData
using .MeshIO:    SurfaceElement
using .MeshIO:    split_groups_by_tag, restrict_to_radiating, reverse_group_normals
using .Periodic:  find_periodic_candidates
using .Streaming: estimate_streaming_cost,
                  write_nekrs_view_factors_streaming
using .Geometry:  quad8_physical_point, quad8_normal_and_area_element,
                  quad4_shape, quad4_physical_point, quad4_normal_and_area_element,
                  line2_shape, line2_physical_point, line2_normal_and_length_element,
                  line3_physical_point, line3_normal_and_length_element
using .ElementBounds: ElementBound, build_element_bound, build_element_bounds,
                      pair_can_see
using .Results:   ViewFactorResult, aggregate_by_group,
                  check_reciprocity, check_closure, enforce_closure
using .Assembly:  compute_view_factors
using .NekExport: write_nekrs_view_factors

export load_mesh,
       load_re2,
       load_vtu,
       compute_view_factors,
       aggregate_by_group,
       check_reciprocity,
       check_closure,
       enforce_closure,
       write_nekrs_view_factors,
       plot_mesh_normals,
       MeshData,
       SurfaceElement,
       split_groups_by_tag,
       restrict_to_radiating,
       reverse_group_normals,
       find_periodic_candidates,
       estimate_streaming_cost,
       write_nekrs_view_factors_streaming,
       ViewFactorResult,
       quad8_physical_point,
       quad8_normal_and_area_element,
       quad4_shape,
       quad4_physical_point,
       quad4_normal_and_area_element,
       line2_shape,
       line2_physical_point,
       line2_normal_and_length_element,
       line3_physical_point,
       line3_normal_and_length_element

"""
    plot_mesh_normals(mesh; normal_scale=nothing, group_colors=nothing,
                      show_nodes=false, show_indices=false) -> Plots.Plot

Visualise mesh elements with normal arrows coloured by physical group.

Requires Plots.jl to be loaded first:
```julia
using Plots
```

Curve meshes (`mesh.mesh_dim == 1`) are drawn in the xy-plane. Surface meshes
are drawn as an xy-projection of the element edges and normals — a quick sanity
check, not a 3-D view.

# Arguments
- `mesh`          : [`MeshData`](@ref) from [`load_mesh`](@ref)
- `normal_scale`  : arrow length in mesh units. Auto-estimated from the
                    bounding box diagonal if omitted.
- `group_colors`  : `Dict{Int,Any}` mapping physical group tag → any colour
                    accepted by Plots.jl (e.g. `:red`, `"#FF0000"`),
                    overriding the automatic palette for specified groups.
- `show_nodes`    : scatter-plot all element nodes.
- `show_indices`  : annotate each element with its index number.

# Returns
The `Plots.Plot` object; save it with `savefig(fig, "file.png")`.

# Example
```julia
using Plots, RadiativeViewFactor
mesh = load_mesh("geometry.msh"; surface_dim=1)
fig  = plot_mesh_normals(mesh; normal_scale=0.05, show_nodes=true)
```
"""
function plot_mesh_normals end

plot_mesh_normals(x; kwargs...) =
    error("plot_mesh_normals requires Plots.jl. Load it first with `using Plots`.")

end # module
