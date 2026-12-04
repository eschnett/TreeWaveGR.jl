# The test files and the tier of each ("Tests" in CODE.md, TreeAMR's
# TESTING.md for the rules). Every test file runs on its own after the
# helper files, so any split of them over processes is a correct one: the
# weights below only balance it. The split itself is the shared module's
# (`suite_plan` in TreeAMR's `test/shared/TreeTests.jl`).

# The helper files every test process includes: the packages the tests
# use, and what more than one test file builds on.
const TEST_HELPERS = ["helpers/common.jl"]

# Every test file in the order a single process runs them, each a
# `testfile`: its seconds at one thread, the first tier that runs it, and
# whether it starts subprocesses of its own. A file in the quick tier may
# still leave testsets to a later tier (`@tier`, `@tier_each`). The
# seconds are each file's alone on the laptop (no forced bounds checks,
# 2026-12-04); they need refreshing only when the groups come out badly
# unbalanced.
const TEST_FILES = [testfile("stencils_tests", 2),
                    testfile("backgrounds_tests", 11),
                    testfile("exact_tests", 12),
                    testfile("evolution_tests", 53),
                    testfile("hole_tests", 22),
                    testfile("driver_tests", 54),
                    testfile("unified_tests", 23),
                    testfile("type_tests", 42),
                    testfile("device_tests", 19),
                    testfile("threading_tests", 36; spawns=true)]

# The cores set aside for the process that runs the thread-independence
# test, where it runs beside the groups: its subprocess of up to four
# threads.
const SPAWNING_CORES = 4

# A group lighter than this is not worth a process of its own, which
# pays the shared compilation again.
const GROUP_SECONDS = 30
