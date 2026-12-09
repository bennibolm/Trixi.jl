@testsnippet P4estMesh3D begin
    EXAMPLES_DIR = joinpath(examples_dir(), "p4est_3d_dgsem")
end

@testitem "P4estMesh3D: elixir_advection_basic.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_basic.jl"),
                        # Expected errors are exactly the same as with TreeMesh!
                        l2=[0.00016263963870641478],
                        linf=[0.0014537194925779984])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advection_limiter_liu_zhang.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(examples_dir(), "tree_3d_dgsem",
                                 "elixir_advection_limiter_liu_zhang.jl"),
                        mesh=P4estMesh((4, 4, 4), polydeg = 3,
                                       coordinates_min = (-1.0, -1.0, -1.0),
                                       coordinates_max = (1.0, 1.0, 1.0),
                                       initial_refinement_level = 1,
                                       periodicity = true),
                        l2=[0.3917747509079011],
                        linf=[1.3569114615249707])
    u = Trixi.wrap_array_native(sol.u[end], semi)
    # matches thresholds = (1e-3,) up to a tolerance
    @test minimum(u) > 1e-3 - 10 * eps()
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advection_unstructured_curved.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_unstructured_curved.jl"),
                        l2=[0.0004750004258546538],
                        linf=[0.026527551737137167])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advection_nonconforming.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_nonconforming.jl"),
                        l2=[0.00253595715323843],
                        linf=[0.016486952252155795])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advection_amr.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_amr.jl"),
                        # Expected errors are exactly the same as with TreeMesh!
                        l2=[9.773852895157622e-6],
                        linf=[0.0005853874124926162])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advection_amr_unstructured_curved.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advection_amr_unstructured_curved.jl"),
                        l2=[1.6163120948209677e-5],
                        linf=[0.0010572201890564834],
                        tspan=(0.0, 1.0))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advection_cubed_sphere.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_cubed_sphere.jl"),
                        l2=[0.002006918015656413],
                        linf=[0.027655117058380085])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advection_restart.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_advection_restart.jl"),
                        l2=[0.002590388934758452],
                        linf=[0.01840757696885409])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_source_terms_nonconforming_unstructured_curved.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonconforming_unstructured_curved.jl"),
                        l2=[
                            4.070355207909268e-5,
                            4.4993257426833716e-5,
                            5.10588457841744e-5,
                            5.102840924036687e-5,
                            0.00019986264001630542
                        ],
                        linf=[
                            0.0016987332417202072,
                            0.003622956808262634,
                            0.002029576258317789,
                            0.0024206977281964193,
                            0.008526972236273522
                        ],
                        tspan=(0.0, 0.01))

    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonconforming_unstructured_curved.jl"),
                        surface_flux=FluxPlusDissipation(flux_ranocha,
                                                         DissipationMatrixWintersEtal()),
                        l2=[
                            4.068002997087932e-5,
                            4.4742882348806466e-5,
                            5.101817697733163e-5,
                            5.100410876233901e-5,
                            0.000199848133462063
                        ],
                        linf=[
                            0.0013080357114820806,
                            0.0028524316301083985,
                            0.0019100643150573582,
                            0.0024800222220195955,
                            0.00830424488849335
                        ],
                        tspan=(0.0, 0.01))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_source_terms_nonperiodic.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonperiodic.jl"),
                        l2=[
                            0.0015106060984283647,
                            0.0014733349038567685,
                            0.00147333490385685,
                            0.001473334903856929,
                            0.0028149479453087093
                        ],
                        linf=[
                            0.008070806335238156,
                            0.009007245083113125,
                            0.009007245083121784,
                            0.009007245083102688,
                            0.01562861968368434
                        ],
                        tspan=(0.0, 1.0))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_free_stream.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_free_stream.jl"),
                        l2=[
                            5.162664597942288e-15,
                            1.941857343642486e-14,
                            2.0232366394187278e-14,
                            2.3381518645408552e-14,
                            7.083114561232324e-14
                        ],
                        linf=[
                            7.269740365245525e-13,
                            3.289868377720495e-12,
                            4.440087186807773e-12,
                            3.8686831516088205e-12,
                            9.412914891981927e-12
                        ],
                        tspan=(0.0, 0.03))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_free_stream.jl (VolumeIntegralPureLGLFiniteVolume)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_free_stream.jl"),
                        volume_integral=VolumeIntegralPureLGLFiniteVolume(flux_hllc),
                        cfl=1.0,
                        l2=[
                            1.9974155101075348e-15,
                            1.1961083306610996e-14,
                            1.2872974022570237e-14,
                            1.5462968285712546e-14,
                            2.6094715468434938e-14
                        ],
                        linf=[
                            2.828848266744899e-13,
                            1.6810441927361808e-12,
                            2.784633634789202e-12,
                            2.8425040099477883e-12,
                            3.7339020764193265e-12
                        ],
                        tspan=(0.0, 0.03))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_free_stream_extruded.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_free_stream_extruded.jl"),
                        l2=[
                            8.444868392439035e-16,
                            4.889826056731442e-15,
                            2.2921260987087585e-15,
                            4.268460455702414e-15,
                            1.1356712092620279e-14
                        ],
                        linf=[
                            7.749356711883593e-14,
                            2.8792246364872653e-13,
                            1.1121659149182506e-13,
                            3.3228975127030935e-13,
                            9.592326932761353e-13
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_free_stream_extruded_fvO2.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_free_stream_extruded_fvO2.jl"),
                        l2=[
                            1.5286679406524262e-16,
                            4.950311927136664e-16,
                            4.69913693630953e-16,
                            4.012046698403924e-16,
                            2.0419659904946413e-15
                        ],
                        linf=[
                            2.220446049250313e-15,
                            3.3029134982598407e-15,
                            7.716050021144838e-15,
                            1.27675647831893e-14,
                            3.019806626980426e-14
                        ],
                        tspan=(0.0, 0.1))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_free_stream_boundaries.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_free_stream_boundaries.jl"),
                        l2=[
                            6.530157034651212e-16, 1.6057829680004379e-15,
                            3.31107455378537e-15, 3.908829498281281e-15,
                            5.048390610424672e-15
                        ],
                        linf=[
                            4.884981308350689e-15, 1.1921019726912618e-14,
                            1.5432100042289676e-14, 2.298161660974074e-14,
                            6.039613253960852e-14
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_free_stream_boundaries_float32.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    # Expected errors are taken from elixir_euler_free_stream_boundaries.jl
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_free_stream_boundaries_float32.jl"),
                        l2=[
                            Float32(6.530157034651212e-16),
                            Float32(1.6057829680004379e-15),
                            Float32(3.31107455378537e-15),
                            Float32(3.908829498281281e-15),
                            Float32(5.048390610424672e-15)
                        ],
                        linf=[
                            Float32(4.884981308350689e-15),
                            Float32(1.1921019726912618e-14),
                            Float32(1.5432100042289676e-14),
                            Float32(2.298161660974074e-14),
                            Float32(6.039613253960852e-14)
                        ],
                        RealT_for_test_tolerances=Float32)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_free_stream_extruded.jl with HLLC FLux" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_free_stream_extruded.jl"),
                        l2=[
                            8.444868392439035e-16,
                            4.889826056731442e-15,
                            2.2921260987087585e-15,
                            4.268460455702414e-15,
                            1.1356712092620279e-14
                        ],
                        linf=[
                            7.749356711883593e-14,
                            4.513472928735496e-13,
                            2.9790059308254513e-13,
                            1.057154364048074e-12,
                            1.6271428648906294e-12
                        ],
                        tspan=(0.0, 0.1),
                        surface_flux=flux_hllc)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_ec.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_ec.jl"),
                        l2=[
                            0.010380390326164493,
                            0.006192950051354618,
                            0.005970674274073704,
                            0.005965831290564327,
                            0.02628875593094754
                        ],
                        linf=[
                            0.3326911600075694,
                            0.2824952141320467,
                            0.41401037398065543,
                            0.45574161423218573,
                            0.8099577682187109
                        ],
                        tspan=(0.0, 0.2))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_ec.jl (flux_chandrashekar)" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_ec.jl"),
                        l2=[
                            0.010368548525287055,
                            0.006216054794583285,
                            0.006020401857347216,
                            0.006019175682769779,
                            0.026228080232814154
                        ],
                        linf=[
                            0.3169376449662026,
                            0.28950510175646726,
                            0.4402523227566396,
                            0.4869168122387365,
                            0.7999141641954051
                        ],
                        tspan=(0.0, 0.2),
                        volume_flux=flux_chandrashekar)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_sedov.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov.jl"),
                        l2=[
                            7.82070951e-02,
                            4.33260474e-02,
                            4.33260474e-02,
                            4.33260474e-02,
                            3.75260911e-01
                        ],
                        linf=[
                            7.45329845e-01,
                            3.21754792e-01,
                            3.21754792e-01,
                            3.21754792e-01,
                            4.76151527e+00
                        ],
                        tspan=(0.0, 0.3))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_sedov_sc_subcell.jl (positivity limiting)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov_sc_subcell.jl"),
                        l2=[
                            0.19989758340725122,
                            0.07753188145592771,
                            0.07753188145592756,
                            0.07753188145592856,
                            0.37211370715320125
                        ],
                        linf=[
                            3.853050125536047,
                            2.5064444090444673,
                            2.506444409044469,
                            2.506444409044468,
                            4.982737828173609
                        ],
                        tspan=(0.0, 0.3))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_sedov_sc_subcell.jl (local limiting)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov_sc_subcell.jl"),
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        max_iterations_newton=30,
                        l2=[
                            0.16710407873886332,
                            0.06527058415686458,
                            0.06527058415696457,
                            0.06527058415695332,
                            0.36210526237569146
                        ],
                        linf=[
                            0.9126970150736116,
                            0.6070577035190963,
                            0.6070577035642496,
                            0.6070577035822069,
                            4.7891834746667525
                        ],
                        tspan=(0.0, 0.3))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_sedov_sc_subcell.jl (smoothness indicator)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov_sc_subcell.jl"),
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        # It doesn't make much of a difference to use the indicator here, but we still want to test it.
                        indicator=IndicatorHennemannGassner(equations, basis;
                                                            alpha_max = 1.0,
                                                            alpha_min = 0.001,
                                                            alpha_smooth = false,
                                                            variable = density_pressure),
                        max_iterations_newton=30,
                        l2=[
                            0.16710411652170556,
                            0.06527058713630006,
                            0.06527058713627355,
                            0.06527058713597099,
                            0.36210526230730633
                        ],
                        linf=[
                            0.912696970949476,
                            0.60705775018353,
                            0.6070577502284282,
                            0.6070577502465864,
                            4.789183446282152
                        ],
                        tspan=(0.0, 0.3))
    limiter = semi.solver.volume_integral.limiter
    @test all(isfinite, limiter.indicator.cache.alpha)
    @test maximum(limiter.indicator.cache.alpha) > 0

    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    # deviations wrt positivity bounds due to use of smoothness indicator
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl"),
                        # l2=[ # TODO
                        # ],
                        # linf=[
                        # ]
                        )

    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    # TODO: The test is still broken. I have to figure out what is going on for 3d rotated/unstructured/curved meshes.
    @test_broken maximum(deviations) <= 1.0e-13

    # Ensure that this test actually exercises mortars whose large-element face
    # traverses at least one tangential coordinate backwards.
    (; solver, cache) = semi
    flipped_mortars = filter(Trixi.eachmortar(solver, cache)) do mortar
        large_indices = cache.mortars.node_indices[2, mortar]
        NodeIndex.IBackward in large_indices || NodeIndex.JBackward in large_indices
    end
    @test !isempty(flipped_mortars)

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

# Write a standard Abaqus mesh file of a Cartesian mesh of [-1, 1]^3 with 2 x 2 x 2 trees,
# whose local coordinate systems are rotated differently. This allows testing the
# handling of the relative orientations of trees at mortars separately from the geometry.
@testsnippet P4estMesh3DRotatedCartesian begin
    # With `rotate = false`, all trees are aligned with the coordinate axes, which yields
    # the same physical mesh with identical tree indices.
    function write_rotated_cartesian_cube_inp(mesh_file; rotate = true)
        n_cells = 2

        # All 24 proper rotations of the reference cube, i.e., the signed permutation
        # matrices with determinant +1. Improper rotations would yield left-handed trees.
        even_permutations = ((1, 2, 3), (2, 3, 1), (3, 1, 2))
        odd_permutations = ((1, 3, 2), (2, 1, 3), (3, 2, 1))
        rotations = Matrix{Int}[]
        for permutation in (even_permutations..., odd_permutations...),
            signs in Iterators.product((1, -1), (1, -1), (1, -1))

            parity = permutation in even_permutations ? 1 : -1
            prod(signs) == parity || continue
            rotation = zeros(Int, 3, 3)
            for row in 1:3
                rotation[row, permutation[row]] = signs[row]
            end
            push!(rotations, rotation)
        end

        # Reference coordinates of the corners in the node order of Abaqus `C3D8` elements
        corners = ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                   (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))
        node_id(i, j, k) = 1 + i + (n_cells + 1) * (j + (n_cells + 1) * k)

        # The elixir `elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl`
        # refines all trees with an even (zero-based) index. Order the cells like a
        # checkerboard such that every inner tree face connects a refined tree with an
        # unrefined one. This creates mortars between many differently rotated pairs of
        # trees.
        cells = vec(collect(Iterators.product(0:(n_cells - 1), 0:(n_cells - 1),
                                              0:(n_cells - 1))))
        cells_even = filter(cell -> iseven(sum(cell)), cells)
        cells_odd = filter(cell -> isodd(sum(cell)), cells)
        cells = collect(Iterators.flatten(zip(cells_even, cells_odd)))

        open(mesh_file, "w") do io
            println(io, "*Heading")
            println(io, " Cartesian cube with rotated trees")
            println(io, "*NODE")
            for k in 0:n_cells, j in 0:n_cells, i in 0:n_cells
                x = -1 + 2 * i / n_cells
                y = -1 + 2 * j / n_cells
                z = -1 + 2 * k / n_cells
                println(io, node_id(i, j, k), ", ", x, ", ", y, ", ", z)
            end
            println(io, "******* E L E M E N T S *************")
            println(io, "*ELEMENT, type=C3D8, ELSET=Volume1")
            for (tree, cell) in enumerate(cells)
                # Use different rotations for all trees (`7` and `24` are coprime)
                if rotate
                    rotation = rotations[mod1(7 * tree, length(rotations))]
                else
                    rotation = [1 0 0; 0 1 0; 0 0 1]
                end
                # The corner `corner` of the reference element is mapped to the physical
                # corner `cell + (rotation * corner + 1) / 2` (in units of cells).
                element_nodes = map(corners) do corner
                    offset = (rotation * collect(corner) .+ 1) .÷ 2
                    return node_id((cell .+ Tuple(offset))...)
                end
                println(io, tree, ", ", join(element_nodes, ", "))
            end
        end

        return mesh_file
    end

    # Weak blast wave of the elixir with a linear instead of a constant density. Outside
    # of the blast, the pressure is constant and the velocity is zero, so the background is
    # in equilibrium. Now, the density varies along all mortar faces. Thus, using a wrong
    # node at a flipped or transposed mortar changes the local bounds of the density.
    function initial_condition_weak_blast_wave_linear_density(x, t,
                                                              equations::CompressibleEulerEquations3D)
        inicenter = SVector(-0.3, 0.2, -0.1)
        r = sqrt(sum(abs2, x - inicenter))
        rho = 1.1 + 0.1 * (x[1] + 2 * x[2] + 3 * x[3])
        p = r > 0.25 ? 1.0 : 2.0
        return prim2cons(SVector(rho, 0.0, 0.0, 0.0, p), equations)
    end

    # Map every node of `semi_a` to the node of `semi_b` at the same physical position.
    # The elements and nodes of both semidiscretizations may be ordered differently (e.g.,
    # because of differently rotated trees). Elements are matched by their centers and
    # nodes by their coordinates. Also return the maximum distance of the matched nodes,
    # which must be at the level of round-off.
    function match_nodes_by_position(semi_a, semi_b)
        x_a = semi_a.cache.elements.node_coordinates
        x_b = semi_b.cache.elements.node_coordinates
        size(x_a) == size(x_b) ||
            throw(ArgumentError("the meshes have different numbers of elements"))
        n_elements = size(x_a)[end]
        x_a = reshape(x_a, size(x_a, 1), :, n_elements)
        x_b = reshape(x_b, size(x_b, 1), :, n_elements)

        element_center(x, element) = vec(sum(view(x, :, :, element), dims = 2)) /
                                     size(x, 2)
        centers_b = [element_center(x_b, element) for element in axes(x_b, 3)]

        mapping = Matrix{Tuple{Int, Int}}(undef, size(x_a, 2), n_elements)
        max_distance = 0.0
        for element_a in axes(x_a, 3)
            center_a = element_center(x_a, element_a)
            element_b = argmin(element -> maximum(abs, centers_b[element] - center_a),
                               axes(x_b, 3))
            for node_a in axes(x_a, 2)
                function distance(node)
                    maximum(abs,
                            view(x_b, :, node, element_b) -
                            view(x_a, :, node_a, element_a))
                end
                node_b = argmin(distance, axes(x_b, 2))
                max_distance = max(max_distance, distance(node_b))
                mapping[node_a, element_a] = (node_b, element_b)
            end
        end

        return mapping, max_distance
    end

    # Maximum difference of two nodal arrays with `n_variables` entries per node, whose
    # nodes are matched by `mapping` (see `match_nodes_by_position`)
    function max_difference_by_position(mapping, array_a, array_b, n_variables)
        n_nodes, n_elements = size(mapping)
        a = reshape(array_a, n_variables, n_nodes, n_elements)
        b = reshape(array_b, n_variables, n_nodes, n_elements)
        max_difference = 0.0
        for element_a in 1:n_elements, node_a in 1:n_nodes
            node_b, element_b = mapping[node_a, element_a]
            max_difference = max(max_difference,
                                 maximum(abs,
                                         view(b, :, node_b, element_b) -
                                         view(a, :, node_a, element_a)))
        end
        return max_difference
    end

    # Compute the first stage and the first time step of the `elixir` on the meshes
    # `mesh_file_a` and `mesh_file_b`, which describe the same physical mesh. Return
    # the maximum differences of the right-hand side, the low-order state, and the
    # local bounds of the first stage, and of the solution after the first time step,
    # as well as the semidiscretization of `mesh_file_b`. The quantities of the first
    # stage depend on the relative orientation of the trees at the mortars, but not yet
    # on the limiting. The time step includes the limiting and the correction at the
    # mortars. The subcell limiting amplifies round-off differences (e.g., from a
    # different order of floating-point operations), so the solutions after the time
    # step agree only up to a larger tolerance.
    function first_step_differences(mod, elixir, mesh_file_a, mesh_file_b, refine_fn_c;
                                    bar_states, dt = 1.0e-3)
        semis = map((mesh_file_a, mesh_file_b)) do mesh_file
            # Store `semi` right away, since the next run overwrites the global variables.
            # Including both runs into the same module reuses the compiled code.
            trixi_include(mod, elixir; mesh_file = mesh_file, refine_fn_c = refine_fn_c,
                          bar_states = bar_states,
                          initial_condition = initial_condition_weak_blast_wave_linear_density,
                          max_iterations_newton = 60, sol = nothing)
            return getfield(mod, :semi)
        end
        # The elixir defines new methods (e.g., the initial condition), so continue in the
        # latest world age
        return Base.invokelatest(_first_step_differences, semis..., dt)
    end

    function _first_step_differences(semi_a, semi_b, dt)
        mapping, max_distance = match_nodes_by_position(semi_a, semi_b)
        n_variables = Trixi.nvariables(semi_a.equations)

        stages = map((semi_a, semi_b)) do semi
            u_ode = compute_coefficients(0.0, semi)
            du_ode = similar(u_ode)
            Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, 0.0)
            u_low_ode = u_ode + dt * du_ode
            # Compute the local bounds (with bar states, they are already computed in the
            # right-hand side) and apply the limiting to a copy of the low-order state
            SubcellLimiterIDPCorrection()(copy(u_low_ode), semi, 0.0, dt,
                                          semi.solver.volume_integral)
            (; limiter) = semi.solver.volume_integral
            (; variable_bounds) = limiter.cache.subcell_limiter_coefficients
            return (; du_ode, u_low_ode,
                    bounds = Dict(key => copy(value)
                                  for (key, value) in variable_bounds))
        end
        stage_a, stage_b = stages

        max_difference_du = max_difference_by_position(mapping, stage_a.du_ode,
                                                       stage_b.du_ode, n_variables)
        max_difference_u_low = max_difference_by_position(mapping, stage_a.u_low_ode,
                                                          stage_b.u_low_ode, n_variables)
        max_difference_bounds = maximum(keys(stage_a.bounds)) do key
            return max_difference_by_position(mapping, stage_a.bounds[key],
                                              stage_b.bounds[key], 1)
        end

        # Perform one complete time step with the fixed time step size `dt` (without the
        # `StepsizeCallback`, whose time step size may differ by round-off)
        u_step = map((semi_a, semi_b)) do semi
            ode = semidiscretize(semi, (0.0, dt))
            alg = Trixi.SimpleSSPRK33(stage_callbacks = (SubcellLimiterIDPCorrection(),))
            sol = Trixi.solve(ode, alg; dt = dt)
            return sol.u[end]
        end
        max_difference_u_step = max_difference_by_position(mapping, u_step...,
                                                           n_variables)

        return (; max_distance, max_difference_du, max_difference_u_low,
                max_difference_bounds, max_difference_u_step, semi_b)
    end
end

@testitem "P4estMesh3D: elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl (Cartesian)" setup=[
    Setup,
    P4estMesh3D,
    P4estMesh3DRotatedCartesian
] tags=[:p4est_part2] begin
    # The unstructured mesh of the elixir has non-planar faces, i.e., it is effectively
    # curvilinear at the mortars. Here, we use a Cartesian mesh with differently rotated
    # trees instead. Thus, this test checks the handling of the relative orientations at
    # mortars separately from the geometry.
    mesh_file_cartesian = write_rotated_cartesian_cube_inp(joinpath(mktempdir(),
                                                                    "cube_cartesian_rotated.inp"))

    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl"),
                        mesh_file=mesh_file_cartesian,
                        initial_condition=initial_condition_weak_blast_wave_linear_density)

    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that this test actually exercises mortars whose large-element face
    # traverses at least one tangential coordinate backwards (flipped) and mortars
    # whose first tangential large-element index follows the second mortar coordinate
    # (transposed).
    (; solver, cache) = semi
    tangential_large_indices = map(Trixi.eachmortar(solver, cache)) do mortar
        large_indices = cache.mortars.node_indices[2, mortar]
        return [index
                for index in large_indices
                if index !== NodeIndex.Begin && index !== NodeIndex.End]
    end
    @test any(tangential_large_indices) do indices
        return NodeIndex.IBackward in indices || NodeIndex.JBackward in indices
    end
    @test any(tangential_large_indices) do indices
        return indices[1] === NodeIndex.JForward || indices[1] === NodeIndex.JBackward
    end

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl (Cartesian, low-order bounds)" setup=[
    Setup,
    P4estMesh3D,
    P4estMesh3DRotatedCartesian
] tags=[:p4est_part2] begin
    # Same as the test above, but without bar states. Then, the local bounds at mortars
    # are computed from the neighboring nodes across the mortar
    # (`calc_bounds_twosided_mortar!` and `calc_bounds_onesided_mortar!`), which depends
    # on the relative orientation of the trees as well.
    mesh_file_cartesian = write_rotated_cartesian_cube_inp(joinpath(mktempdir(),
                                                                    "cube_cartesian_rotated.inp"))

    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl"),
                        mesh_file=mesh_file_cartesian,
                        initial_condition=initial_condition_weak_blast_wave_linear_density,
                        bar_states=false, cfl=0.3)

    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl (rotation invariance)" setup=[
    Setup,
    P4estMesh3D,
    P4estMesh3DRotatedCartesian
] tags=[:p4est_part2] begin
    # Compute the first stage and the first time step of the elixir on the same physical
    # Cartesian mesh twice: once with aligned trees and once with differently rotated trees.
    # Only the relative orientations of the trees at the mortars differ, so the right-hand
    # side, the low-order state, and the local bounds must agree up to round-off, and the
    # solution after the time step (including the limiting and the correction at the
    # mortars, only with bar states, see below) up to a small tolerance. In contrast to the
    # bounds check, this also detects orientation errors that still result in attainable
    # bounds, e.g., wrong mortar fluxes, bounds that are too wide, or a correction with the
    # antidiffusive flux of a wrong node.
    mesh_file_aligned = write_rotated_cartesian_cube_inp(joinpath(mktempdir(),
                                                                  "cube_cartesian_aligned.inp");
                                                         rotate = false)
    mesh_file_rotated = write_rotated_cartesian_cube_inp(joinpath(mktempdir(),
                                                                  "cube_cartesian_rotated.inp"))

    # The elixir refines a corner child of the trees in local coordinates. Its physical
    # position depends on the rotation of the tree. Instead, refine all children of every
    # tree with an even (zero-based) index, which yields the same physical mesh for both
    # orientations. Thanks to the checkerboard ordering of the trees, all inner tree faces
    # are mortars.
    refine_even_trees = @cfunction((p8est, which_tree, quadrant)->begin
                                       quadrant_obj = unsafe_load(quadrant)
                                       return Cint(iseven(convert(Int, which_tree)) &&
                                                   quadrant_obj.level < 1)
                                   end,
                                   Cint,
                                   (Ptr{Trixi.p8est_t}, Ptr{Trixi.p4est_topidx_t},
                                    Ptr{Trixi.p8est_quadrant_t}))

    elixir = joinpath(EXAMPLES_DIR,
                      "elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl")

    # The local bounds are computed differently at mortars with bar states and with the
    # low-order solution, so check both
    for bar_states in (true, false)
        differences = first_step_differences(@__MODULE__, elixir, mesh_file_aligned,
                                             mesh_file_rotated, refine_even_trees;
                                             bar_states)
        @test differences.max_distance <= 1.0e-14
        @test differences.max_difference_du <= 1.0e-11
        @test differences.max_difference_u_low <= 1.0e-13
        @test differences.max_difference_bounds <= 1.0e-13
        # With low-order bounds, the density at some nodes is exactly at its local bound.
        # Then, the two-sided Zalesak-type limiter at mortars switches the whole mortar to
        # low order for an antidiffusive flux at the level of round-off, but not for an
        # exactly vanishing one. This amplifies round-off differences to about 1e-4 in 2D.
        # Thus, compare the solutions after the time step only with bar states.
        if bar_states
            @test differences.max_difference_u_step <= 1.0e-12
        end

        # Ensure that the rotated mesh contains flipped and transposed mortars
        # (see the test "... (Cartesian)" above)
        (; solver, cache) = differences.semi_b
        @test Trixi.nmortars(solver, cache) == 12
        tangential_large_indices = map(Trixi.eachmortar(solver, cache)) do mortar
            large_indices = cache.mortars.node_indices[2, mortar]
            return [index
                    for index in large_indices
                    if index !== NodeIndex.Begin && index !== NodeIndex.End]
        end
        @test any(tangential_large_indices) do indices
            return NodeIndex.IBackward in indices || NodeIndex.JBackward in indices
        end
        @test any(tangential_large_indices) do indices
            return indices[1] === NodeIndex.JForward || indices[1] === NodeIndex.JBackward
        end
    end
end

@testitem "P4estMesh3D: elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl (sheared)" setup=[
    Setup,
    P4estMesh3D,
    P4estMesh3DRotatedCartesian
] tags=[:p4est_part2] begin
    # Affine (sheared) version of the Cartesian mesh with differently rotated trees.
    # The mesh is not Cartesian, but all faces are planar parallelograms. Thus, the
    # normal vectors of the large element at a mortar are exactly four times the
    # (negative) normal vectors of the small elements, which is assumed by the low-order
    # mortar flux (see `calc_mortar_flux_low_order!`). In contrast, the unstructured mesh
    # of the elixir has non-planar faces, where this assumption does not hold.
    mesh_file_cartesian = write_rotated_cartesian_cube_inp(joinpath(mktempdir(),
                                                                    "cube_cartesian_rotated.inp"))

    function mapping_sheared(x, y, z)
        return SVector(x + 0.3 * y + 0.1 * z,
                       y + 0.2 * z,
                       z + 0.1 * x)
    end

    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_weak_blast_wave_nonconforming_rotated_sc_subcell.jl"),
                        mesh_file=mesh_file_cartesian,
                        mesh=P4estMesh{3}(mesh_file_cartesian, polydeg = 3,
                                          mapping = mapping_sheared,
                                          initial_refinement_level = 0))

    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_sedov_sc_subcell.jl (local limiting, nonperiodic)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov_sc_subcell.jl"),
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        max_iterations_newton=50,
                        periodicity=false,
                        boundary_conditions=BoundaryConditionDirichlet(initial_condition),
                        l2=[
                            0.16710407873886313,
                            0.06527058415686458,
                            0.06527058415696457,
                            0.06527058415695332,
                            0.36210526237569146
                        ],
                        linf=[
                            0.9126970150736116,
                            0.6070577035190963,
                            0.6070577035642496,
                            0.6070577035822069,
                            4.7891834746667525
                        ],
                        tspan=(0.0, 0.3))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_sedov_sc_subcell.jl (local limiting with bar states, nonperiodic)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov_sc_subcell.jl"),
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        max_iterations_newton=50,
                        periodicity=false,
                        boundary_conditions=BoundaryConditionDirichlet(initial_condition),
                        bar_states=true,
                        cfl=0.9,
                        l2=[
                            0.20664092797058328,
                            0.07834477074929494,
                            0.07834477074918578,
                            0.07834477074927687,
                            0.36844071095834796
                        ],
                        linf=[
                            2.1955119237023903,
                            1.7688566505434293,
                            1.768856650542477,
                            1.7688566505386643,
                            4.874632571970922
                        ],
                        tspan=(0.0, 0.3))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_sedov.jl (HLLE)" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_sedov.jl"),
                        l2=[
                            0.09946224487902565,
                            0.04863386374672001,
                            0.048633863746720116,
                            0.04863386374672032,
                            0.3751015774232693
                        ],
                        linf=[
                            0.789241521871487,
                            0.42046970270100276,
                            0.42046970270100276,
                            0.4204697027010028,
                            4.730877375538398
                        ],
                        tspan=(0.0, 0.3),
                        surface_flux=flux_hlle)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_mortar_sc_subcell.jl (conservation)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_mortar_sc_subcell.jl"),
                        tspan=(0.0, 0.2),
                        pure_low_order=true)
    # Check for conservation
    state_integrals = Trixi.integrate(sol.u[2], semi)
    initial_state_integrals = analysis_callback.affect!.initial_state_integrals

    @test isapprox(state_integrals[1], initial_state_integrals[1], atol = 1e-12)
    @test isapprox(state_integrals[2], initial_state_integrals[2], atol = 1e-12)
    @test isapprox(state_integrals[3], initial_state_integrals[3], atol = 1e-12)
    @test isapprox(state_integrals[4], initial_state_integrals[4], atol = 1e-12)
    @test isapprox(state_integrals[5], initial_state_integrals[5], atol = 5e-11)
end

@testitem "P4estMesh3D: elixir_euler_mortar_sc_subcell.jl (no limiting)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_mortar_sc_subcell.jl"),
                        l2=[
                            0.007562214045239935,
                            0.00756221404523994,
                            0.007562214045239941,
                            0.007562214045239938,
                            0.011343321067859378
                        ],
                        linf=[
                            0.14571974943732954,
                            0.14571974943732954,
                            0.14571974943732943,
                            0.14571974943732932,
                            0.21857962415599363
                        ],
                        tspan=(0.0, 0.2))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh3D: elixir_euler_mortar_sc_subcell.jl (positivity limiting)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_mortar_sc_subcell.jl"),
                        positivity_variables_cons=["rho"],
                        positivity_variables_nonlinear=[pressure],
                        l2=[
                            0.007562214045239936,
                            0.007562214045239943,
                            0.007562214045239941,
                            0.007562214045239942,
                            0.011343321067859404
                        ],
                        linf=[
                            0.14571974943732954,
                            0.14571974943732965,
                            0.14571974943732957,
                            0.1457197494373294,
                            0.21857962415599363
                        ],
                        tspan=(0.0, 0.2))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15000)
end

@testitem "P4estMesh3D: elixir_euler_mortar_sc_subcell.jl (local limiting)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_mortar_sc_subcell.jl"),
                        positivity_variables_cons=["rho"],
                        positivity_variables_nonlinear=[pressure],
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        cfl=0.7,
                        l2=[
                            0.003892927829999574,
                            0.0038929278299995734,
                            0.003892927829999573,
                            0.003892927829999575,
                            0.00583939174499918
                        ],
                        linf=[
                            0.13349603922970077,
                            0.13349603922970088,
                            0.1334960392297011,
                            0.13349603922970088,
                            0.20024405884454977
                        ],
                        tspan=(0.0, 0.1),)
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    # The entropy bound is of order 1e3 here (rho_0 = 0.01, p = 1). Newton's method accepts
    # deviations relative to the bound (abstol * |bound| ≈ 1.6e-11), so the absolute
    # deviation is larger than in other setups.
    @test maximum(deviations) <= 2.0e-11

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_mortar_sc_subcell.jl (local limiting with bar states)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_mortar_sc_subcell.jl"),
                        positivity_variables_cons=["rho"],
                        positivity_variables_nonlinear=[pressure],
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        cfl=0.9,
                        bar_states=true,
                        l2=[
                            0.0007711908984677641,
                            0.0007711908984677654,
                            0.0007711908984677653,
                            0.0007711908984677654,
                            0.0011567863477016428
                        ],
                        linf=[
                            0.014715333928634389,
                            0.014715333928634389,
                            0.014715333928634389,
                            0.014715333928634389,
                            0.022073000892951278
                        ],
                        tspan=(0.0, 0.02),)
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    # The entropy bound is of order 1e3 here (rho_0 = 0.01, p = 1). Newton's method accepts
    # deviations relative to the bound (abstol * |bound| ≈ 1.6e-11), so the absolute
    # deviation is larger than in other setups.
    @test maximum(deviations) <= 2.0e-11

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_mortar_sc_subcell.jl (smoothness indicator)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_mortar_sc_subcell.jl"),
                        positivity_variables_cons=["rho"],
                        positivity_variables_nonlinear=[pressure],
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        indicator=IndicatorHennemannGassner(equations, basis;
                                                            alpha_max = 1.0,
                                                            alpha_min = 0.001,
                                                            alpha_smooth = false,
                                                            variable = density_pressure),
                        cfl=0.7,
                        l2=[
                            0.0038906347490625516,
                            0.0038906347490625533,
                            0.0038906347490625538,
                            0.0038906347490625533,
                            0.00583595212359348
                        ],
                        linf=[
                            0.13511338699170905,
                            0.135113386991709,
                            0.135113386991709,
                            0.13511338699170927,
                            0.2026700804875632
                        ],
                        tspan=(0.0, 0.1),)
    limiter = semi.solver.volume_integral.limiter
    @test all(isfinite, limiter.indicator.cache.alpha)
    @test maximum(limiter.indicator.cache.alpha) > 0

    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    # deviations wrt positivity bounds due to use of smoothness indicator
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_source_terms_nonconforming_earth.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonconforming_earth.jl"),
                        l2=[
                            2.6344746702983662e-6,
                            2.6658075090562718e-6,
                            2.704786453209594e-6,
                            2.703043852342655e-6,
                            1.0642547599835283e-5
                        ],
                        linf=[
                            1.8922755265826652e-5,
                            2.5970792253637853e-5,
                            2.59662162456209e-5,
                            2.596621623851547e-5,
                            6.590474876944086e-5
                        ],
                        # Decrease tolerance of adaptive time stepping to get similar results across different systems
                        abstol=1.0e-11, reltol=1.0e-11,
                        tspan=(0.0, 2.0e4))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_circular_wind_nonconforming.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_circular_wind_nonconforming.jl"),
                        l2=[
                            1.5737711609657832e-7,
                            3.8630261900166194e-5,
                            3.8672287531936816e-5,
                            3.6865116098660796e-5,
                            0.05508620970403884
                        ],
                        linf=[
                            2.268845333053271e-6,
                            0.000531462302113539,
                            0.0005314624461298934,
                            0.0005129931254772464,
                            0.7942778058932163
                        ],
                        tspan=(0.0, 2e2))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_baroclinic_instability.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_baroclinic_instability.jl"),
                        l2=[
                            6.725093801700048e-7,
                            0.00021710076010951073,
                            0.0004386796338203878,
                            0.00020836270267103122,
                            0.07601887903440395
                        ],
                        linf=[
                            1.9107530539574924e-5,
                            0.02980358831035801,
                            0.048476331898047564,
                            0.02200137344113612,
                            4.848310144356219
                        ],
                        tspan=(0.0, 1e2),
                        # Decrease tolerance of adaptive time stepping to get similar results across different systems
                        abstol=1.0e-9, reltol=1.0e-9)
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_source_terms_nonperiodic_hohqmesh.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonperiodic_hohqmesh.jl"),
                        l2=[
                            0.0042023406458005464,
                            0.004122532789279737,
                            0.0042448149597303616,
                            0.0036361316700401765,
                            0.007389845952982495
                        ],
                        linf=[
                            0.04530610539892499,
                            0.02765695110527666,
                            0.05670295599308606,
                            0.048396544302230504,
                            0.1154589758186293
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_tandem_spheres.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_tandem_spheres.jl"),
                        # Strict tols to avoid issues with different systems (CI vs local machines)
                        tspan=(0.0, 1e-3), tols=1e-8,
                        l2=[
                            1.4563595831943405e-6,
                            1.1433846164578946e-6,
                            6.45964041497078e-7,
                            6.446228703680879e-7,
                            3.648646693902689e-6
                        ],
                        linf=[
                            0.08928818652777637,
                            0.09007801634411498,
                            0.04241320785718675,
                            0.04253018852293939,
                            0.22552627764127076
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_free_stream_hybrid_mesh.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_free_stream_hybrid_mesh.jl"),
                        l2=[
                            6.459343647140878e-16,
                            1.6402804603545678e-15,
                            2.0956682982886904e-15,
                            2.3267454534698676e-15,
                            3.802615222445529e-15
                        ],
                        linf=[
                            1.1657341758564144e-14,
                            1.6056600493641326e-14,
                            3.5665914666083154e-14,
                            3.68594044175552e-14,
                            6.217248937900877e-14
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_source_terms_nonperiodic_hohqmesh_sc_subcell.jl (positivity limiting)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonperiodic_hohqmesh_sc_subcell.jl"),
                        l2=[
                            0.0010625880666563514,
                            0.0011220178360278588,
                            0.001175570902488149,
                            0.0013866847769005606,
                            0.002942603300074813
                        ],
                        linf=[
                            0.019666290518305374,
                            0.019355047676718584,
                            0.02588920954597862,
                            0.022936612741258244,
                            0.04983574326863449
                        ],
                        tspan=(0.0, 0.3))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_source_terms_nonperiodic_hohqmesh_sc_subcell.jl (local limiting)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonperiodic_hohqmesh_sc_subcell.jl"),
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        max_iterations_newton=30,
                        l2=[
                            0.0154966209970497,
                            0.015618336651674206,
                            0.015504908933683717,
                            0.01721129288206793,
                            0.0655221623420597
                        ],
                        linf=[
                            0.07817566973342349,
                            0.11728130311884066,
                            0.11269917421444986,
                            0.08129233683135717,
                            0.30178873431989395
                        ],
                        tspan=(0.0, 0.3))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_euler_source_terms_nonperiodic_hohqmesh_sc_subcell.jl (local limiting with bar states)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_source_terms_nonperiodic_hohqmesh_sc_subcell.jl"),
                        local_twosided_variables_cons=["rho"],
                        local_onesided_variables_nonlinear=[(entropy_guermond_etal,
                                                             min)],
                        max_iterations_newton=30,
                        bar_states=true,
                        cfl=0.9,
                        l2=[
                            0.01388115935058726,
                            0.012900579990090585,
                            0.012834496420163384,
                            0.013889734737157086,
                            0.05340616553798114
                        ],
                        linf=[
                            0.11189794386116692,
                            0.10684535899357916,
                            0.12603898365517008,
                            0.14332314456406703,
                            0.3155614999848879
                        ],
                        tspan=(0.0, 0.3))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    # TODO: The bar state should consider the source terms. This is currently not implemented.
    # Therefore, this test is broken.
    @test_broken maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_mhd_alfven_wave_er.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_mhd_alfven_wave_er.jl"),
                        l2=[
                            0.005134130040244181,
                            0.010230227879059531,
                            0.006830967920339279,
                            0.013009869849363363,
                            0.014156421580732355,
                            0.010057716622589004,
                            0.0065840204031814625,
                            0.012477696035301746,
                            0.001199375886326767
                        ],
                        linf=[
                            0.02034957886348243,
                            0.04516283172637105,
                            0.024173565140199412,
                            0.050144513086875855,
                            0.06545980419975983,
                            0.0433659188690384,
                            0.038041617206837075,
                            0.051518104947560955,
                            0.00904840866390417
                        ])
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_mhd_alfven_wave_nonconforming.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_mhd_alfven_wave_nonconforming.jl"),
                        l2=[
                            0.00017971806092102337,
                            0.0006136967511485613,
                            0.00022822690442389585,
                            0.0007226600407757523,
                            0.0007161606001252864,
                            0.0006066793297079816,
                            0.00027683929523419356,
                            0.0007102147790412794,
                            0.00018359046756855172
                        ],
                        linf=[
                            0.001149714620982456,
                            0.004384918175901309,
                            0.0012563090800819937,
                            0.0046327018891871435,
                            0.003125895329334938,
                            0.004268429815377117,
                            0.001771589463308465,
                            0.005043147336750528,
                            0.0014542473645139543
                        ],
                        tspan=(0.0, 0.25))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_mhd_alfven_wave_nonconforming.jl (combined fluxes)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    # Load the fluxes combining conservative and nonconservative terms,
    # which are equivalent to the fluxes used in the elixir below.
    # We do not need to run this simulation, so we replace `sol = solve(...)`
    # by `sol = nothing`.
    trixi_include(@__MODULE__,
                  joinpath(EXAMPLES_DIR,
                           "elixir_mhd_alfven_wave_combined_fluxes_nonperiodic.jl"),
                  sol = nothing)

    # Use the same reference values as for the separate fluxes
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_mhd_alfven_wave_nonconforming.jl"),
                        l2=[
                            0.00017971806092102337,
                            0.0006136967511485613,
                            0.00022822690442389585,
                            0.0007226600407757523,
                            0.0007161606001252864,
                            0.0006066793297079816,
                            0.00027683929523419356,
                            0.0007102147790412794,
                            0.00018359046756855172
                        ],
                        linf=[
                            0.001149714620982456,
                            0.004384918175901309,
                            0.0012563090800819937,
                            0.0046327018891871435,
                            0.003125895329334938,
                            0.004268429815377117,
                            0.001771589463308465,
                            0.005043147336750528,
                            0.0014542473645139543
                        ],
                        solver=DGSEM(polydeg = 3,
                                     surface_flux = flux_hlle_nonconservative_powell,
                                     volume_integral = VolumeIntegralFluxDifferencing(flux_hindenlang_gassner_nonconservative_powell)),
                        tspan=(0.0, 0.25))

    # Make sure that the combined fluxes are used at mortars
    @test Trixi.nmortars(semi.solver, semi.cache) > 0

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_mhd_alfven_wave_nonperiodic.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_mhd_alfven_wave_nonperiodic.jl"),
                        l2=[
                            0.0001795929488059728,
                            0.0006165064652297039,
                            0.00022508366253058242,
                            0.0007252370187585684,
                            0.0007091879657138232,
                            0.0006104452763743072,
                            0.00027600132305446366,
                            0.0007168330368898018,
                            0.00020630565764640023
                        ],
                        linf=[
                            0.0011186617893810258,
                            0.004669712257139982,
                            0.0017793465002012357,
                            0.0047545329934178815,
                            0.004206493885438256,
                            0.004508985775530383,
                            0.001311986834732104,
                            0.005049041672472443,
                            0.0010719469892041644
                        ],
                        tspan=(0.0, 0.25))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_mhd_shockcapturing_amr.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_shockcapturing_amr.jl"),
                        l2=[
                            0.003230574555611937,
                            0.0035055385332353607,
                            0.00367603144467607,
                            0.0035613609448183568,
                            0.011371218399250963,
                            0.003053930455986979,
                            0.004239667341302796,
                            0.0030571586497968673,
                            0.0001622024325472736
                        ],
                        linf=[
                            0.11596394565891233,
                            0.11916244400971865,
                            0.16735969384585622,
                            0.14459732569870357,
                            0.4673566414490513,
                            0.11018098674910393,
                            0.1618795525489103,
                            0.1099319721127251,
                            0.02318074464594008
                        ],
                        tspan=(0.0, 0.02))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_mhd_shockcapturing_subcell.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_shockcapturing_subcell.jl"),
                        l2=[
                            0.006730075146256812,
                            0.008638805907532009,
                            0.00897701279901548,
                            0.008546672467455378,
                            0.02854913045939227,
                            0.0057905980903299285,
                            0.00747864170209343,
                            0.0058453383988252,
                            0.00027697787865261044
                        ],
                        linf=[
                            0.31496146464110897,
                            0.27626882389825913,
                            0.5102601120025463,
                            0.29000383110149186,
                            0.9543945497713979,
                            0.2621034666688682,
                            0.22948077325140226,
                            0.2855633887244069,
                            0.03262972123157465
                        ],
                        tspan=(0.0, 0.04))
    limiter = semi.solver.volume_integral.limiter
    deviations = collect(values(limiter.cache.idp_bounds_delta_global))
    @test all(isfinite, deviations)
    @test maximum(deviations) <= 1.0e-13

    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    # Larger values for allowed allocations due to usage of custom
    # integrator which are not *recorded* for the methods from
    # OrdinaryDiffEq.jl
    # Corresponding issue: https://github.com/trixi-framework/Trixi.jl/issues/1877
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 15_000)
end

@testitem "P4estMesh3D: elixir_mhd_amr_entropy_bounded.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_mhd_amr_entropy_bounded.jl"),
                        l2=[
                            0.005429460998014611,
                            0.006185025311927924,
                            0.012171667165675916,
                            0.006181452482844896,
                            0.035065636950935425,
                            0.004954183875450467,
                            0.006581212549975798,
                            0.005008804366387311,
                            0.00046961153322887554
                        ],
                        linf=[
                            0.18655823822323492,
                            0.2039706973119556,
                            0.3701182388876679,
                            0.23329247633917313,
                            1.0345872724689724,
                            0.18407131753884975,
                            0.20599765274654913,
                            0.188852408277848,
                            0.04080792401038258
                        ],
                        tspan=(0.0, 0.04))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_linearizedeuler_convergence.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_linearizedeuler_convergence.jl"),
                        l2=[
                            0.04452389418193219, 0.03688186699434862,
                            0.03688186699434861, 0.03688186699434858,
                            0.044523894181932186
                        ],
                        linf=[
                            0.2295447498696467, 0.058369658071546704,
                            0.05836965807154648, 0.05836965807154648, 0.2295447498696468
                        ])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advectionconservative_shear_flow.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionconservative_shear_flow.jl"),
                        l2=[0.00519048662880307],
                        linf=[0.026769982125784075])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advectionconservative_source_terms_nonconforming.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionconservative_source_terms_nonconforming.jl"),
                        l2=[0.01080549145175204],
                        linf=[0.08535203150832649])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advectionconservative_source_terms_nonconforming.jl (flux differencing)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    # The central flux of the linear equation results in the same discretization as the
    # weak form volume integral (up to round-off errors)
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionconservative_source_terms_nonconforming.jl"),
                        solver=DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs,
                                     volume_integral = VolumeIntegralFluxDifferencing(flux_central)),
                        l2=[0.010805491451752015],
                        linf=[0.08535203150832515])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advectionconservative_source_terms_nonconforming.jl (FluxTurbo)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    # `FluxTurbo` results in the same discretization as the plain `flux_central`
    # (up to round-off errors), see the test above
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionconservative_source_terms_nonconforming.jl"),
                        solver=DGSEM(polydeg = 3, surface_flux = flux_lax_friedrichs,
                                     volume_integral = VolumeIntegralFluxDifferencing(FluxTurbo(flux_central))),
                        l2=[0.010805491451752015],
                        linf=[0.08535203150832515])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advectionnonconservative_source_terms_nonconforming.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionnonconservative_source_terms_nonconforming.jl"),
                        l2=[0.0023544877254049017],
                        linf=[0.02091570013800048])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advectionnonconservative_source_terms_nonconforming.jl (FluxTurbo)" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    # `FluxTurbo` results in the same discretization as the plain tuple of fluxes
    # (up to round-off errors), see the test above
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionnonconservative_source_terms_nonconforming.jl"),
                        volume_flux=FluxTurbo(flux_central, flux_nonconservative_central),
                        l2=[0.0023544877254049017],
                        linf=[0.02091570013800048])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_advectionnonconservative_free_stream_nonconforming.jl" setup=[
    Setup,
    P4estMesh3D
] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_advectionnonconservative_free_stream_nonconforming.jl"),
                        l2=[2.2815930561249495e-16],
                        linf=[1.3100631690576847e-14])
    # The velocity is discontinuous at interfaces and mortars
    (; aux_interface, aux_mortar) = semi.cache.aux_vars
    @test !(aux_interface[1, :, :, :, :] ≈ aux_interface[2, :, :, :, :])
    @test !(aux_mortar[1, :, :, :, :, :] ≈ aux_mortar[2, :, :, :, :, :])
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

@testitem "P4estMesh3D: elixir_euler_weak_blast_wave_amr.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR, "elixir_euler_weak_blast_wave_amr.jl"),
                        l2=[
                            0.006397126301849624,
                            0.012720295217888025,
                            0.01318988235587869,
                            0.013097523277007118,
                            0.10426475175103048
                        ],
                        linf=[
                            0.3065455410983535,
                            0.6592659455041433,
                            0.6262896448939657,
                            0.5631502851030113,
                            3.0893593575020954
                        ],
                        tspan=(0.0, 0.0125))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
    # Check for conservation
    state_integrals = Trixi.integrate(sol.u[2], semi)
    initial_state_integrals = analysis_callback.affect!.initial_state_integrals

    @test isapprox(state_integrals[1], initial_state_integrals[1], atol = 1e-13)
    @test isapprox(state_integrals[2], initial_state_integrals[2], atol = 1e-13)
    @test isapprox(state_integrals[3], initial_state_integrals[3], atol = 1e-13)
    @test isapprox(state_integrals[4], initial_state_integrals[4], atol = 1e-13)
    @test isapprox(state_integrals[5], initial_state_integrals[5], atol = 1e-13)
end

# Surface integrals of the pressure computed via `AnalysisSurfaceIntegral` on a curved
# mesh of [-1, 1]^3. The pressure p = 2 + y (1 + x) (1 + z) yields
# ∮ p n_x dS = ∫ ∂p/∂x dV = 0, ∮ p n_y dS = ∫ ∂p/∂y dV = 8, and
# ∫_{y = 1} p dS = ∫∫ 2 + (1 + x) (1 + z) dx dz = 12.
# The mapping keeps the boundary planar but distorts the boundary faces.
@testsnippet SurfaceIntegralsCurvedMesh3D begin
    function surface_integrals_curved_mesh_3d()
        equations = CompressibleEulerEquations3D(1.4)
        function initial_condition(x, t, equations)
            p = 2 + x[2] * (1 + x[1]) * (1 + x[3])
            return prim2cons(SVector(1.0, 0.0, 0.0, 0.0, p), equations)
        end
        function mapping(xi, eta, zeta)
            return SVector(xi + 0.05 * sinpi(xi) * (2 + eta + zeta),
                           eta + 0.05 * sinpi(eta) * (2 + zeta + xi),
                           zeta + 0.05 * sinpi(zeta) * (2 + xi + eta))
        end
        polydeg = 3
        solver = DGSEM(polydeg = polydeg, surface_flux = flux_lax_friedrichs)
        mesh = P4estMesh((4, 4, 4); polydeg, mapping, periodicity = false)
        boundary_condition = BoundaryConditionDirichlet(initial_condition)
        boundary_conditions = (; x_neg = boundary_condition, x_pos = boundary_condition,
                               y_neg = boundary_condition, y_pos = boundary_condition,
                               z_neg = boundary_condition, z_pos = boundary_condition)
        semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver;
                                            boundary_conditions)

        # With these free-stream values, the coefficients are the surface integrals
        # of p (n ⋅ ψ)
        aoa, rho_inf, u_inf, a_inf = 0.0, 1.0, 1.0, 2.0
        all_boundaries = (:x_neg, :x_pos, :y_neg, :y_pos, :z_neg, :z_pos)
        lift = AnalysisSurfaceIntegral(all_boundaries,
                                       LiftCoefficientPressure3D(aoa, rho_inf, u_inf,
                                                                 a_inf))
        drag = AnalysisSurfaceIntegral(all_boundaries,
                                       DragCoefficientPressure3D(aoa, rho_inf, u_inf,
                                                                 a_inf))
        lift_top = AnalysisSurfaceIntegral((:y_pos,),
                                           LiftCoefficientPressure3D(aoa, rho_inf, u_inf,
                                                                     a_inf))

        # The right-hand side evaluation prolongs the solution to the boundaries
        u_ode = compute_coefficients(0.0, semi)
        du_ode = similar(u_ode)
        Trixi.rhs_hyperbolic!(du_ode, u_ode, semi, 0.0)
        # `wrap_array` may not keep `u_ode` and `du_ode` alive
        GC.@preserve u_ode du_ode begin
            u = Trixi.wrap_array(u_ode, semi)
            du = Trixi.wrap_array(du_ode, semi)
            return (Trixi.analyze(lift, du, u, 0.0, semi),
                    Trixi.analyze(drag, du, u, 0.0, semi),
                    Trixi.analyze(lift_top, du, u, 0.0, semi))
        end
    end
end

@testitem "P4estMesh3D: AnalysisSurfaceIntegral on curved mesh" setup=[
    Setup,
    SurfaceIntegralsCurvedMesh3D
] tags=[:p4est_part2] begin
    lift, drag, lift_top = surface_integrals_curved_mesh_3d()
    @test isapprox(lift, 8; atol = 1.0e-5)
    @test isapprox(drag, 0; atol = 1.0e-5)
    @test isapprox(lift_top, 12; atol = 1.0e-5)
end

@testitem "P4estMesh3D: elixir_euler_ONERA_M6_wing.jl" setup=[Setup, P4estMesh3D] tags=[:p4est_part2] begin
    @test_trixi_include(joinpath(EXAMPLES_DIR,
                                 "elixir_euler_ONERA_M6_wing.jl"),
                        l2=[
                            5.327066020924117e-8,
                            2.80976570476027e-8,
                            4.3866299071977515e-8,
                            2.7370729466369376e-8,
                            1.5199788880307453e-7
                        ],
                        linf=[
                            0.05744067831996991,
                            0.04819836936434463,
                            0.05781352954447377,
                            0.005198158826601687,
                            0.1647489333623069
                        ],
                        tspan=(0.0, 2e-8))
    # Ensure that we do not have excessive memory allocations
    # (e.g., from type instabilities)
    @test_allocations(Trixi.rhs_hyperbolic!, semi, sol, 1000)
end

# Multi-ion MHD tests
