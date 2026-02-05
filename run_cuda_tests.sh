#!/bin/bash
# Script to run CUDA tests with proper WSL2 library path

# Set WSL2 library path for CUDA
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

# Run CUDA tests
echo "Running CUDA kernel tests..."
/home/nikita/projects/papers/build/test_cuda_kernels --gtest_filter=CudaKernelsTest*

echo ""
echo "To run tests manually:"
echo "  LD_LIBRARY_PATH=/usr/lib/wsl/lib:/lib/x86_64-linux-gnu /home/nikita/projects/papers/build/test_cuda_kernels --gtest_filter=CudaKernelsTest*"
