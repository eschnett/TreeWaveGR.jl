# The driver: a run in chunks, with a regrid between chunks
# (`CODE.md`, "Refinement and the driver").
#
# Each chunk is a fixed number of equal RK4 steps on one mesh, sized by the
# characteristic speed at the chunk's start. Between chunks: a record of the
# state and its error against the exact solution, the observer, a regrid,
# and a checkpoint. This is TreeGeneralizedHarmonic's and TreeHydro's loop,
# with nothing of their physics.

"""
    chunk_count(t_end, chunk) -> n

The number of chunks of a run to `t_end` in chunks of `chunk`: `t_end/chunk`
rounded up — unless it is within a few ulps of an integer, which it then
is. `0.07/0.01` is `7.000000000000001` in `Float64`, and a bare `ceil` would
add an eighth chunk from `t_end` to `t_end`; `0.33/0.03` would add a twelfth
a few ulps long. IMEXRungeKutta derives its step count the same way.
"""
function chunk_count(t_end::T, chunk::T) where {T}
    r = t_end / chunk
    n = floor(r + one(r) / 2)
    return n >= 1 && abs(r - n) <= 4 * eps(r) ? _toint(n) : ceilint(r)
end

"""
    chunk_end(c, chunk, t_end) -> t

The time at the end of chunk `c` of a run to `t_end` in chunks of `chunk`:
`c · chunk`, or `t_end` for the last ([`chunk_count`](@ref)). Computed rather
than accumulated, so that a restart after chunk `c` starts at the same bits.
"""
chunk_end(c::Integer, chunk::T, t_end::T) where {T} =
    c >= chunk_count(t_end, chunk) ? t_end : c * chunk

"""
    evolve!(T, case; N, roots, q = 4, t_end, chunk = t_end, cfl = 1/4,
            refinement = nothing, buffer = :auto, maxpasses = 10,
            coefficients = :auto, backend = CPU(), observer = nothing,
            checkpoint = nothing, checkpoint_every = 1, restart = nothing,
            types = ()) -> NamedTuple

Run `case` from its exact state at `t = 0` to `t_end`, in chunks of
`chunk`, on a forest of `roots` blocks of `N^D` points at order `q`.

- `refinement` — a [`Refinement`](@ref), or `nothing` for a fixed mesh. With
  one, the initial mesh is adapted to the exact initial data
  (`adapt_to_initial_data!`, at most `maxpasses` passes), and the mesh is
  regridded between chunks. `buffer` is the regrid's margin in cells;
  `:auto` derives it from the distance the fastest characteristic travels in
  one chunk ([`refinement_buffer`](@ref)).
- `observer(p, t, u, row)` is called after every chunk, with the problem,
  the time, the state vector and the chunk's record. `p.fs`'s working array
  then holds `u`, ghosts filled. `u` is the integrator's own state, stepped
  in place by the next chunk: copy it to keep it.
- `checkpoint` — a path prefix; a checkpoint is written after every
  `checkpoint_every` chunks and after the last, at
  [`checkpoint_path`](@ref)`(checkpoint, c)`, after the regrid.
- `restart` — the path of such a checkpoint: the run continues from it, as
  if it had not stopped. The case and the keywords must be the run's own.

Returns `(; records, forest, fs, u, t, nsteps, nregrids, passes)`; `fs`'s
working array holds the final `u`, ghosts filled. A `refinement` in another
floating-point type is converted to `T`.
`records` holds one `NamedTuple` of `Float64`s and counts per chunk:
`chunk`, `t`, `nsteps`, `nblocks`, `maxlevel`, `l2`/`linf` (the state's
error against the exact solution) and `norm` (the state's `L2` norm).
"""
function evolve!(::Type{T}, case::WaveCase{D}; N::Integer, roots, q::Integer=4, t_end,
                 chunk=t_end, cfl=1 // 4, refinement=nothing, buffer=:auto,
                 maxpasses::Integer=10, coefficients::Symbol=:auto, backend=CPU(),
                 observer=nothing, checkpoint=nothing, checkpoint_every::Integer=1,
                 restart=nothing, types=()) where {T,D}
    case = retype(T, case)
    refinement = refinement === nothing ? nothing : retype(T, refinement)
    t_end, chunk = convert(T, t_end), convert(T, chunk)
    t_end > 0 || throw(ArgumentError("t_end must be positive, got $t_end"))
    chunk > 0 || throw(ArgumentError("chunk must be positive, got $chunk"))
    nchunks = chunk_count(t_end, chunk)
    ops = wave_operators(q)

    nsteps_total, nregrids, passes = 0, 0, 0
    if restart === nothing
        forest = wave_forest(T, case; N=N, roots=roots)
        fs = state_fieldset(forest, q; backend=backend)
        c0 = 0
        if refinement === nothing
            schedule = GhostSchedule(fs, ops)
            fill_exact!(fs, case, zero(T))
        else
            buf = regrid_buffer(T, buffer, case, refinement, chunk; N=N, roots=roots, q=q,
                                coefficients=coefficients)
            schedule, passes, converged = adapt_to_initial_data!(
                fs, ops; initial=exact_callback(case, zero(T)),
                flags=f -> wave_flags(f, refinement, zero(T)), buffer=buf,
                maxpasses=maxpasses, boundary=_dirichlet(case, forest, zero(T)))
            converged || @warn "The initial mesh was still changing after " *
                               "$maxpasses passes; the run starts on the last one."
        end
        # Unified: the exact data's copies across a periodic wrap differ by
        # rounding (`CODE.md`, "Every state is unified").
        u = statevector(fs)
        gather!(u, fs)
        unify!(u, fs, schedule)
    else
        run = load_run(restart; backend=backend, types=types)
        run.data.q == q || throw(ArgumentError(
            "$restart was written at order q = $(run.data.q), this run is at q = $q"))
        run.forest.N == N || throw(ArgumentError(
            "$restart has blocks of N = $(run.forest.N), this run has N = $N"))
        forest, fs, u = run.forest, run.fs, run.u
        eltype(u) === T || throw(ArgumentError(
            "$restart holds a state of $(eltype(u)), this run is in $T"))
        schedule = GhostSchedule(fs, ops)
        # A checkpoint written before every state was unified holds
        # copies that drifted; on a later one this changes no bit.
        unify!(u, fs, schedule)
        c0 = run.data.chunk
        nsteps_total, nregrids = run.data.nsteps, run.data.nregrids
        passes = run.data.passes
    end
    buf = refinement === nothing ? 0 :
          regrid_buffer(T, buffer, case, refinement, chunk; N=N, roots=roots, q=q,
                        coefficients=coefficients)

    records = NamedTuple[]
    t = c0 == 0 ? zero(T) : chunk_end(c0, chunk, t_end)
    p = nothing
    integ = nothing
    for c in (c0 + 1):nchunks
        stop = chunk_end(c, chunk, t_end)
        if p === nothing
            p = WaveProblem(fs, schedule, case; q=q, coefficients=coefficients)
            integ = nothing
        end
        stop > t || throw(ErrorException(
            "chunk $c ends at $stop, not after its start $t: the chunk ends must increase"))
        nsteps = wave_steps(p, t, stop; cfl=cfl)
        # The previous chunk's scratch, while the mesh is the one it was
        # allocated for (`integ` is reset with `p` after a regrid).
        integ = wave_integrator(p, u, t, stop, nsteps; alias_u0=true, reuse=integ)
        IRK.solve!(integ)
        u = integ.u
        t = stop
        nsteps_total += nsteps
        row = chunk_record(p, u, t, c, nsteps)
        push!(records, row)
        observer === nothing || observer(p, t, u, row)

        if refinement !== nothing && c < nchunks
            boundary = _dirichlet(case, forest, t)
            flags = wave_flags(fs, refinement, t)
            if regrid!(forest, fs => schedule; flags=flags, buffer=buf, boundary=boundary)
                schedule = GhostSchedule(fs, ops)
                # `regrid!` does not unify; the hook prescribes no wall
                # plane, so `unify!` does what a fill would.
                u = statevector(fs)
                gather!(u, fs)
                unify!(u, fs, schedule)
                p = nothing
                nregrids += 1
            end
        end
        if checkpoint !== nothing && (c % checkpoint_every == 0 || c == nchunks)
            save_run(checkpoint_path(checkpoint, c), forest, fs, u; chunk=c,
                     nsteps=nsteps_total, nregrids=nregrids, passes=passes, q=q)
        end
    end
    return (; records, forest, fs, u, t, nsteps=nsteps_total, nregrids, passes)
end

# The regrid margin: `buffer` itself, or from the distance the fastest
# characteristic travels in one chunk, measured on the unrefined forest at
# `t = 0` — a function of the run's arguments alone, so that a restart
# derives the same margin as the run it continues.
function regrid_buffer(::Type{T}, buffer, case, refinement, chunk; N, roots, q,
                       coefficients) where {T}
    buffer === :auto || return Int(buffer)
    forest = wave_forest(T, case; N=N, roots=roots)
    fs = state_fieldset(forest, q)
    p = WaveProblem(fs, GhostSchedule(fs, wave_operators(q)), case; q=q,
                    coefficients=coefficients)
    travel = max_speed(p, 0) * chunk
    return refinement_buffer(forest, refinement.maxlevel_cap, travel)
end

# One chunk's record: the state's error against the exact
# solution and its norm, as `Float64`s, and the mesh's size. The exact state is formed in the
# working array, which is then refilled from `u`, ghosts and all: the
# observer, the regrid's criterion and the caller of `evolve!` read the
# working array, and must find the evolved state there, not the exact one.
function chunk_record(p::WaveProblem{T}, u, t, c, nsteps) where {T}
    fs = p.fs
    err = u .- exact_statevector(fs, p.case, t, p.schedule)
    scatter!(fs, u)
    fill_ghosts!(fs, p.schedule; boundary=_dirichlet(p.case, fs.forest, t))
    return (; chunk=c, t=tofloat64(t), nsteps, nblocks=nblocks(fs),
            maxlevel=maxlevel(fs.forest), l2=tofloat64(volume_weighted_norm(fs, err)),
            linf=tofloat64(volume_weighted_norm(fs, err; p=Inf)),
            norm=tofloat64(volume_weighted_norm(fs, u)))
end
