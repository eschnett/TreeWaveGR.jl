# Every state is unified (`CODE.md`, "Every state is unified"; TreeAMR's
# `docs/src/unified.md`): every copy of a shared point holds its primary's
# value, bit for bit, in the initial data and after every step, on every
# kind of face this package's runs meet.

# Cases by the faces they put shared points on.
const UNIFIED_CASES = [
    ("periodic wrap and coarse-fine faces, D=2",
     WaveCase(Background{2}(GaugeWave(0.1, 1.0)), PlaneWave(1.0, [2π, 2π, 0]);
              extents=((0.0, 1.0), (0.0, 1.0)), periodic=(true, true)),
     (; N=8, roots=2, refined=true)),
    ("outer faces and coarse-fine faces, D=2",
     WaveCase(Background{2}(MovingGrid(1.5, 0.3, 0.5)), PlaneWave(1.0, [2π, π, 0]);
              extents=((0.0, 1.0), (0.0, 1.0)), ε=0.25),
     (; N=8, roots=2, refined=true)),
    ("outer faces and coarse-fine faces, D=3",
     WaveCase(Background{3}(ShiftedMinkowski(0.4, 0.5)), PlaneWave(1.0, [π, π / 2, π / 2]);
              extents=((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5))),
     (; N=8, roots=2, refined=true)),
    ("a reflecting face, D=3",
     WaveCase(Background{3}(KerrSchild(1.0, 0.6)), StaticHole(1.0, 0.6);
              extents=((3.0, 5.0), (-1.0, 1.0), (0.0, 1.0)),
              reflecting=((false, false), (false, false), (true, false)), ε=0.25),
     (; N=8, roots=(2, 2, 1), refined=false)),
    ("a rotating seam, D=3",
     WaveCase(Background{3}(KerrSchild(1.0, 0.6)), StaticHole(1.0, 0.6);
              extents=((0.0, 2.0), (0.0, 2.0), (3.0, 5.0)), rotating=(1, 2), ε=0.25),
     (; N=8, roots=(1, 1, 1), refined=false)),
]

@testset "Every state is unified: $name" for (name, case, mesh) in UNIFIED_CASES
    forest, fs, p = wave_setup(Float64, case; N=mesh.N, roots=mesh.roots,
                               refined=mesh.refined)
    u0 = exact_statevector(fs, case, 0, p.schedule)
    @test isunified(u0, fs, p.schedule)
    @test isequal(exact_statevector(fs, case, 0), u0)     # with its own schedule
    du = similar(u0)
    wave_rhs!(du, u0, p, 0)
    @test isunified(du, fs, p.schedule)
    nsteps = 4
    integ = wave_integrator(p, u0, 0, nsteps * minimum_spacing(forest) / 8, nsteps)
    ok = true
    for _ in 1:nsteps
        TreeWaveGR.IRK.step!(integ)
        ok &= isunified(integ.u, fs, p.schedule)
    end
    @test ok
end

@testset "The driver's states are unified, across regrids" begin
    seen = Ref(true)
    observer = (p, t, u, row) -> (seen[] &= isunified(u, p.fs, p.schedule))
    r = evolve!(Float64, PULSE_CASE; N=8, roots=4, t_end=1 // 8, chunk=1 // 32,
                refinement=PULSE_CRITERION, observer=observer)
    @test r.nregrids > 0
    @test seen[]
    @test isunified(r.u, r.fs, GhostSchedule(r.fs, wave_operators(4)))
end
