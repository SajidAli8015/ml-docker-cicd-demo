#!/bin/bash
# run_tests.sh — Runs the FastAPI test suite using pytest.
# Requires model artifacts to exist (run setup.sh first).

set -e  # exit immediately if pytest reports failures

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

echo "=== Running API tests ==="
echo ""

# Run pytest with verbose output (-v) so each test name is shown.
# Tests live in backend/tests/ and import main.py directly via PYTHONPATH.
# The -v flag makes CI logs easier to read when a specific test fails.
PYTHONPATH=backend pytest backend/tests/ -v

EXIT_CODE=$?

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "=== All tests passed ==="
else
    echo "=== Tests FAILED (exit code $EXIT_CODE) ==="
fi

exit $EXIT_CODE
