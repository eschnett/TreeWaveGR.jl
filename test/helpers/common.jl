# What more than one test file uses, so that every test file runs on its
# own after this one (`TEST_HELPERS` in `test_groups.jl`): the packages
# the tests use, and the backgrounds, the setup and the pulse that
# several files build on. It calls nothing at include time beyond
# constructing them.

using ForwardDiff
using KernelAbstractions
using LinearAlgebra
using MultiFloats
using Random
using SpacetimeMetrics
using StaticArrays
using TreeAMR
using TreeWaveGR

# --- the backgrounds (`backgrounds_tests.jl`, `exact_tests.jl`) -------------

# A spread of backgrounds in three dimensions: every SpacetimeMetrics wrapper
# this package knows the chart map of, and the two model metrics.
const BACKGROUNDS_3D = (
    Minkowski(),
    KerrSchild(1.0, 0.0),
    KerrSchild(1.0, 0.6),
    KerrSchild(1.0, 0.9),
    translate(KerrSchild(1.0, 0.6), [0.0, 0.5, -0.25, 0.125]),
    rotate(KerrSchild(1.0, 0.6), 0.3, 0.4, 0.5),
    boost(KerrSchild(1.0, 0.0), [0.3, 0.0, 0.0]),
    boost(KerrSchild(1.0, 0.0), [0.6, 0.0, 0.0]),
    boost(KerrSchild(1.0, 0.6), [0.0, 0.42, 0.42]),
    GaugeWave(0.1, 2.0),
    SineShift(0.2, 2.0),
    ShiftedMinkowski(0.4, 1.0),
    MovingGrid(1.5, 0.5, 0.0),
    ConstantShift([1.5, 0.25, -0.5]),
    River(1.0),
)

# Points well away from every hole above (the holes sit within a few M of
# the origin).
const POINTS_3D = ((3.5, 1.25, 2.0), (-2.75, 3.0, -1.5), (1.5, -2.5, 3.25))

# --- the setup and the right-hand side's error (`evolution_tests.jl`,
# `hole_tests.jl`, `unified_tests.jl`) ----------------------------------------

# The setup the tests of the right-hand side and the runs start from.
function wave_setup(T, case; N, roots, q=4, refined=false, coefficients=:auto)
    forest = wave_forest(T, case; N=N, roots=roots, refined=refined)
    fs = state_fieldset(forest, q)
    p = WaveProblem(fs, GhostSchedule(fs, wave_operators(q)), case; q=q,
                    coefficients=coefficients)
    return forest, fs, p
end

"""
The right-hand side at the exact state at time `t`, against the exact time
derivative of the state there (a sixth-order central difference in `t`, of
the exact state, with step `1/64`): the truncation error of the spatial
operator alone, with no time integration and no accumulation.
"""
function rhs_error(T, case; N, roots, q=4, t=1 // 4, refined=false, coefficients=:auto)
    forest, fs, p = wave_setup(T, case; N=N, roots=roots, q=q, refined=refined,
                               coefficients=coefficients)
    tt = T(t)
    u = exact_statevector(fs, case, tt)
    du = similar(u)
    wave_rhs!(du, u, p, tt)
    δ = T(1 // 64)
    w = derivative_weights(T, Val(6), Val(1))
    dudt = zero(u)
    for (k, j) in enumerate(-3:3)
        j == 0 && continue
        dudt .+= w[k] .* exact_statevector(fs, case, tt + j * δ)
    end
    dudt ./= δ
    return (; err=volume_weighted_norm(fs, du .- dudt), h=minimum_spacing(T, forest),
            scale=volume_weighted_norm(fs, dudt))
end

# --- the pulse (`driver_tests.jl`, `unified_tests.jl`) -----------------------

# A pulse crossing the unit square diagonally, and the criterion that tracks
# it two levels deep.
const PULSE_CASE = WaveCase(Background{2}(Minkowski()),
                            PlanePulse(1.0, [1.0, 0.5, 0], 0.08, 0.3);
                            extents=((0.0, 1.0), (0.0, 1.0)), ε=0.25)
const PULSE_CRITERION = Refinement(Float64, Val(2); refine_tol=0.05, coarsen_tol=0.01,
                                   maxlevel_cap=2)
