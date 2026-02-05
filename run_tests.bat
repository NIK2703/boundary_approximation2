@echo off
REM Скрипт для сборки и запуска тестов на Windows

echo === Building tests ===
mkdir build 2>nul
cd build

if errorlevel 1 (
    echo Failed to create build directory
    exit /b 1
)

cmake .. -DBUILD_TESTS=ON
if errorlevel 1 (
    echo CMake configuration failed
    exit /b 1
)

cmake --build . --parallel
if errorlevel 1 (
    echo Build failed
    exit /b 1
)

echo.
echo === Running tests ===
ctest --output-on-failure --verbose
if errorlevel 1 (
    echo.
    echo Some tests failed!
    exit /b 1
) else (
    echo.
    echo All tests passed!
)

cd ..
