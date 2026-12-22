# Working notes for Claude in TreeWaveGR.jl

Read `CODE.md` first — it is the design document and states *why* things
are the way they are. This file is only about mechanics.

## What this package is

The scalar wave equation on fixed curved backgrounds, on
[TreeAMR.jl](https://github.com/eschnett/TreeAMR.jl): the testbed for
TreeExcision (`../TreeExcision`, `GOAL.md` there), with the principal part of
TreeGeneralizedHarmonic's `Π` equation. TreeAMR is the mesh;
SpacetimeMetrics supplies the backgrounds; this package is the equation.

Three rules:

- **No mesh machinery.** Trees, ghosts, interpolation and reductions belong
  in TreeAMR. If something is missing there, say so — the route is a TreeAMR
  release, not a workaround here.
- **No singularity handling.** That is TreeExcision's. What this package
  owns is the seam (`StencilProvider`, `wave_rhs_point`, the split
  `prepare_rhs!`/`launch_rhs!`); keep the main kernel's hot path free of
  excision logic.
- **Every test case has an exact solution.** A new background either comes
  with an `inner_coordinates` method (and passes the pullback test) or with a
  solution of its own (and passes the `□u = 0` test in `test/exact_tests.jl`).

## Commands

The tests run in tiers, each within a budget, by the rules of TreeAMR's
`TESTING.md`, which hold for every Tree* repository; `CODE.md`, "Tests",
says what is in which tier here. The tier variable is
`TREEWAVEGR_TEST_TIER` (`quick` unless set; `gate`, `full`). A run sizes
itself by its core budget (`TREE_TEST_CORES`, three unless set), never
by the machine, and takes the machine-wide test lock, waiting for it
while another run holds it. The layout over processes, the tiers and the
lock are TreeAMR's shared test code, `test/shared/TreeTests.jl`, which
`runtests.jl` includes from the TreeAMR it tests against.

**Before opening a pull request, run the local run**: the quick tier,
in processes of one thread, then the thread-independence test (the
budget is 5 min; `CODE.md`, "Tests", has the time):

```bash
JULIA_NUM_PRECOMPILE_TASKS=3 julia --project=. -e 'using Pkg; Pkg.test()'
```

One file or several, after the helpers, in one process:

```bash
julia --project=test test/runtests.jl evolution_tests
```

`Pkg.test` does not inherit `-t`; the thread-independence test spawns its
own subprocess at another count either way.

**Before a merge, the gate**: the gate tier on a cluster, on the pull
request's head commit, as `jobs/gate.toml` (a CPU node: bounds-checked,
and on threads) and `jobs/gate-gpu.toml` (the device tests on CUDA, in
`Float64` and `Float32`). `ci/gate.sh` finds TreeAMR's script in the
test environment, which must be instantiated, and runs it on this
repository: it snapshots the commit, submits both and reports; with
`--post` it sets the commit status `gate`, which a session may do on the
head commit of a pull request it opened and nowhere else. `TESTING.md`
is the standing answer for these jobs:

```bash
ci/gate.sh submit --site symmetry --post
```

```bash
ci/gate.sh collect --site symmetry --post
```

Run on a GPU. No device package is a dependency, so this needs an
environment of its own — once, then reuse it:

```bash
julia --project=/tmp/twgrgpu -e 'using Pkg; Pkg.develop(path=".")
    Pkg.add(url="https://github.com/eschnett/SpacetimeMetrics.jl", rev="main")
    Pkg.add(["Metal", "KernelAbstractions", "MultiFloats", "TreeAMR", "Test",
             "StaticArrays", "ForwardDiff", "Random", "LinearAlgebra"])'
TREEWAVEGR_TEST_BACKEND=metal julia --project=/tmp/twgrgpu test/runtests.jl device_tests
julia --project=/tmp/twgrgpu bench/rhs.jl --backend=metal --type=f32
```

Unset, `TREEWAVEGR_TEST_BACKEND` runs `test/device_tests.jl` on `CPU()`.
Metal has no `Float64`, so the device tests run in `Float32` there;
`TREEWAVEGR_TEST_T=Float32` or `Float64` chooses the type elsewhere.

## Things that will bite

- **Julia 1.13 is the floor**, and CI tests only 1.13. Erik raised it
  from 1.11 on 2026-10-16, for all Tree* packages: supporting the older
  versions slows development and is not useful at the moment. Do not add
  `VERSION` checks or shims for anything older.
- **A pull request and a push to `main` run the quick tier** on Linux,
  bounds checks forced, in two jobs (the plain files, and the
  thread-independence test); the gate tier, macOS (arm64) and coverage
  run on a schedule, daily when `main` changed and every Monday, and
  Markdown-only changes and tags run nothing (TreeAMR's `TESTING.md`).
  So **run the local run before opening a pull request**, which is the
  arm64 run the pull request does not get, **and the gate before it is
  merged** ("Commands").
- **The dependencies come from three places.** TreeAMR and HDF5 are in
  the General registry (`[compat]` `"0.4.2"`, the first 0.4 release with
  the checkpoint functions, and `"0.17"`, which this package loads only for
  TreeAMR's checkpoint extension: do not remove it as unused);
  SpacetimeMetrics and IMEXRungeKutta are not, and are located by
  `[sources]` entries pointing at GitHub `main`. `Pkg.add` rewrites `Project.toml` and drops comments.
  The local checkouts in `~/src/jl/` are *not* what is tested.
- **The CPU is a device.** From TreeAMR 0.4 (KernelAbstractions 0.10,
  PoCL) every function TreeAMR calls in a kernel — the exact state, the
  Dirichlet hook, the coefficient fill, the firing criterion, the RHS and
  speed kernels — compiles as device code on `CPU()` too: no reduction
  over a range (`sum(f, 1:D)`; use a tuple), no non-bits capture, no
  allocation, no C call. Nor a non-bits element type: a field set of
  `BigFloat` cannot be formed, so `test/type_tests.jl`'s reference run is
  `Float64x2` (TreeAMR's `docs/src/migration04.md`).
- **Sampled and analytic coefficients agree to rounding, not bit for bit.**
  The fill kernel and the RHS kernel are different compilations, and
  ForwardDiff's `muladd`s fuse differently in them. Do not write a test that
  asks for `==` between them, or between a kernel and a host evaluation of
  `wave_coefficients`.
- **A slice is not a symmetry reduction.** `Background{D}` with `D < 3` takes
  the leading block of the 4-metric at zero dropped coordinates. An exact
  solution of the full metric is a solution on the slice only if nothing
  couples to a dropped axis: no shift, wave number or boost component along
  one. `WaveCase` checks the metric (`check_slice`, to rounding) and, at
  `D < 3`, evaluates `□u` of the solution at a few points of the domain
  (`check_wave_equation`), which catches what the metric cannot show: a
  wave number along a dropped axis, or a boost of boost-invariant Minkowski
  along one.
- **Every stored state is unified** (TreeAMR's rule, Erik, 2026-12-01;
  `CODE.md`, "Every state is unified"). A new code path that writes a
  state — a right-hand side, initial data, a perturbation, a limiter
  that fired, a regrid — ends with `unify!(u, fs, schedule)`. Do not
  settle or unify before a read instead. `test/unified_tests.jl` fails at
  once on a path that forgets.
- **Dirichlet on every ghost over-specifies the outgoing modes.** The RHS at
  the exact state converges at `q`; a long run converges at `q − 1`. Keep
  convergence runs short or periodic (`CODE.md`, "Boundaries").
- **RK4 is not exact on a polynomial solution** with time-dependent
  boundary data (stage order one). Compare precisions against a reference
  run, not against zero.
- **MultiFloats has no transcendentals.** Software-float tests run
  `ConstantShift` with `PolynomialWave`; `tofloat64` and `ceilint` are the
  conversions (`src/precision.jl`). `Float64(::Float32x2)` is a
  `MethodError`.
- **A case in `Float64` literals is retyped at every entry point**
  (`retype`). A new entry point that builds a run must call it, or a
  `Float32` kernel computes in `Float64` and Metal refuses to compile it
  ("unsupported use of double value"). A new metric or solution type needs
  an unparameterized constructor taking its fields, which `retype` rebuilds
  it with.
- **Closures that become kernel arguments capture only `isbits` values** —
  never a `Type` (use `convert(eltype(x), t)` / `oftype`), never a name
  assigned twice (a `Core.Box`).

## Conventions

- `TODO.md`, if it exists, is Erik's. Do not modify it.
- Spec first: a design change goes into `CODE.md` with the code.
- Copies from TreeGeneralizedHarmonic say so in their header, and keep its
  weights, summation orders and names, so that the two stay comparable.
