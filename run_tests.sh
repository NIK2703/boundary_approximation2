#!/bin/bash

# Скрипт для сборки и запуска тестов

set -e

echo "=== Building tests ==="
mkdir -p build
cd build

if ! cmake .. -DBUILD_TESTS=ON; then
    echo "CMake configuration failed"
    exit 1
fi

if ! cmake --build . --parallel; then
    echo "Build failed"
    exit 1
fi

echo ""
echo "=== Running tests ==="
if ctest --output-on-failure --verbose; then
    echo ""
    echo "All tests passed!"
    exit 0
else
    echo ""
    echo "Some tests failed!"
    exit 1
fi
