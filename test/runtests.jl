# The test suite (TreeAMR's TESTING.md has the rules; "Tests" in CODE.md
# what is in which tier). With no arguments it runs the files of this
# run's tier, `TREEWAVEGR_TEST_TIER` (`quick` unless set; `gate`, `full`),
# split over as many processes as the core budget allows,
# `TREE_TEST_CORES` (3 unless set), holding the machine-wide test lock.
# With test file names as arguments it runs those, in this process:
#
#     julia --project=test test/runtests.jl evolution_tests hole_tests
#
# which is also how each process of the suite is started. `--plain` and
# `--subprocesses` narrow the suite to the files that start no subprocess
# of their own, or to the one that does (the thread-independence test):
# the two halves CI runs as two jobs. `TREE_TEST_VERBOSE=1` prints every
# testset's time.
#
# The suite is expected to pass, with identical numbers, at any thread
# count. `Pkg.test` does not inherit `-t`, so the thread count has to be
# passed explicitly (`CLAUDE.md`).
#
# The shared test code, `TreeTests`, comes from the TreeAMR this suite
# tests against, which ships its `test/` directory.

using Test
using TreeAMR

include(joinpath(pkgdir(TreeAMR), "test", "shared", "TreeTests.jl"))
using .TreeTests

const TIER = set_tier!("TreeWaveGR")
include("test_groups.jl")

const VERBOSE = get(ENV, "TREE_TEST_VERBOSE", "") == "1"

const START = time()
const PASSED = Ref(false)

const OPTIONS = filter(startswith("--"), ARGS)
const NAMED = filter(!startswith("--"), ARGS)
issubset(OPTIONS, ("--plain", "--subprocesses")) ||
    throw(ArgumentError("the options are --plain (the files that start no subprocess) " *
                        "and --subprocesses (the one that does); got " * join(OPTIONS, " ")))

if isempty(NAMED)
    # The suite: this process starts the others and waits for them.
    const PLAN = suite_plan(filter(f -> f.spawns ? !("--plain" in OPTIONS) :
                                        !("--subprocesses" in OPTIONS),
                                   tier_files(TEST_FILES));
                            spawning_cores=SPAWNING_CORES, group_seconds=GROUP_SECONDS)
    const NPROCESSES = suite_processes(PLAN)
    @info "Running the $TIER tier of the tests in $(length(PLAN.groups)) process(es) " *
          "of $(PLAN.threads) thread(s), on a budget of $(PLAN.budget) cores"
    try
        with_test_lock() do
            @testset "TreeWaveGR.jl" begin
                @testset "Every test file is in a tier" begin
                    # A file that `TEST_FILES` does not name runs in no
                    # tier, and nothing else would notice.
                    @test isempty(unlisted_test_files(TEST_FILES, @__DIR__))
                end
                run_suite(PLAN, @__FILE__)
            end
        end
        PASSED[] = true
    finally
        report_left_out(; files=left_out_files(TEST_FILES))
        println("\nAt most $NPROCESSES test process(es) at a time.")
        report_outcome("TreeWaveGR", PASSED[], time() - START)
    end
else
    foreach(f -> include(joinpath(@__DIR__, f)), TEST_HELPERS)

    const SELECTED = selected_test_files(TEST_FILES, NAMED)
    @info "Running $(length(SELECTED)) test file(s) in the $TIER tier on " *
          "$(Threads.nthreads()) thread(s)"

    try
        with_test_lock() do
            @testset verbose = VERBOSE "TreeWaveGR.jl" begin
                for file in SELECTED
                    timed(file) do
                        include("$file.jl")
                    end
                end
            end
        end
        PASSED[] = true
    finally
        report_times()
        report_left_out()
        report_outcome("TreeWaveGR", PASSED[], time() - START)
    end
end
