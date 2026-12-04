#!/bin/bash
# The gate (TreeAMR's TESTING.md): TreeAMR's script, on this repository.
here=$(cd "$(dirname "$0")/.." && pwd)
exec bash "$(julia --startup-file=no --project="$here/test" -e \
    'print(dirname(dirname(Base.find_package("TreeAMR"))))')/ci/gate.sh" "$@"
