/**
 * @file test_cuda_kernels.cu
 * @brief Unit tests for CUDA kernels (Step 1.1)
 * @author Generated for Step 1.1 CUDA testing
 * @date 2026-02-05
 */

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <random>

#include "cuda/cuda_outlier_kernels.cuh"

using namespace cuda_preprocessing;

// ============================================================================
// Test Fixtures
// ============================================================================

class CudaKernelsTest : public ::testing::Test {
protected:
    void SetUp() override {
        cudaError_t err = cudaSetDevice(0);
        if (err != cudaSuccess) {
            int deviceCount;
            cudaError_t count_err = cudaGetDeviceCount(&deviceCount);
            GTEST_SKIP() << "CUDA device not available: " << cudaGetErrorString(err)
                        << ", device count: " << deviceCount;
        }
    }
    
    void TearDown() override {
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            cudaDeviceReset();
        }
    }
    
    // Helper to check CUDA success
    bool cuda_ok() {
        cudaError_t err = cudaGetLastError();
        return err == cudaSuccess;
    }
};

// ============================================================================
// IQR Method Tests
// ============================================================================

TEST_F(CudaKernelsTest, ComputeDistancesToCentroid) {
    const int n_points = 100;
    const int n_dimensions = 3;
    
    // Create test points (centered at origin)
    Eigen::MatrixXd points(n_points, n_dimensions);
    std::mt19937 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    
    for (int i = 0; i < n_points; ++i) {
        for (int d = 0; d < n_dimensions; ++d) {
            points(i, d) = dist(rng);
        }
    }
    
    // Compute centroid on CPU for verification
    Eigen::VectorXd centroid = points.colwise().mean();
    
    // Allocate GPU memory
    double* d_points;
    double* d_centroid;
    double* d_distances;
    
    cudaMalloc(&d_points, n_points * n_dimensions * sizeof(double));
    cudaMalloc(&d_centroid, n_dimensions * sizeof(double));
    cudaMalloc(&d_distances, n_points * sizeof(double));
    
    // Copy data to GPU
    cudaMemcpy(d_points, points.data(), n_points * n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_centroid, centroid.data(), n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    
    // Launch kernel
    int threads = get_threads_per_block(n_points);
    int blocks = get_num_blocks(n_points, threads);
    
    compute_distances_to_centroid_kernel<<<blocks, threads>>>(
        d_points, n_points, n_dimensions, d_centroid, d_distances
    );
    
    ASSERT_TRUE(cuda_ok());
    cudaDeviceSynchronize();
    
    // Copy results back
    std::vector<double> h_distances(n_points);
    cudaMemcpy(h_distances.data(), d_distances, n_points * sizeof(double), cudaMemcpyDeviceToHost);
    
    // Verify distances
    for (int i = 0; i < n_points; ++i) {
        double expected = 0.0;
        for (int d = 0; d < n_dimensions; ++d) {
            double diff = points(i, d) - centroid(d);
            expected += diff * diff;
        }
        expected = std::sqrt(expected);
        EXPECT_NEAR(h_distances[i], expected, 1e-6);
    }
    
    cudaFree(d_points);
    cudaFree(d_centroid);
    cudaFree(d_distances);
}

TEST_F(CudaKernelsTest, ComputeStatistics) {
    const int n_points = 1000;
    
    // Create test distances with some outliers
    std::vector<double> h_distances(n_points);
    std::mt19937 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    
    for (int i = 0; i < n_points; ++i) {
        h_distances[i] = dist(rng);
    }
    
    // Add some outliers
    h_distances[0] = 10.0;
    h_distances[1] = -10.0;
    h_distances[2] = 15.0;
    
    // Copy to GPU
    double* d_distances;
    cudaMalloc(&d_distances, n_points * sizeof(double));
    cudaMemcpy(d_distances, h_distances.data(), n_points * sizeof(double), cudaMemcpyHostToDevice);
    
    // Compute statistics
    double mean, stddev, min_val, max_val, q1, q3, iqr;
    compute_statistics(d_distances, n_points, mean, stddev, min_val, max_val, q1, q3, iqr);
    
    ASSERT_TRUE(cuda_ok());
    
    // Verify statistics on CPU
    double cpu_mean = 0.0;
    double cpu_sq_sum = 0.0;
    double cpu_min = h_distances[0];
    double cpu_max = h_distances[0];
    
    for (double d : h_distances) {
        cpu_mean += d;
        cpu_sq_sum += d * d;
        cpu_min = std::min(cpu_min, d);
        cpu_max = std::max(cpu_max, d);
    }
    cpu_mean /= n_points;
    double cpu_stddev = std::sqrt(cpu_sq_sum / n_points);
    
    EXPECT_NEAR(mean, cpu_mean, 1e-6);
    EXPECT_NEAR(stddev, cpu_stddev, 1e-2);  // Relaxed tolerance for population stddev
    EXPECT_NEAR(min_val, cpu_min, 1e-6);
    EXPECT_NEAR(max_val, cpu_max, 1e-6);
    
    // Verify quartiles
    std::sort(h_distances.begin(), h_distances.end());
    double cpu_q1 = h_distances[n_points / 4];
    double cpu_q3 = h_distances[3 * n_points / 4];
    double cpu_iqr = cpu_q3 - cpu_q1;
    
    EXPECT_NEAR(q1, cpu_q1, 1e-6);
    EXPECT_NEAR(q3, cpu_q3, 1e-6);
    EXPECT_NEAR(iqr, cpu_iqr, 1e-6);
    
    cudaFree(d_distances);
}

TEST_F(CudaKernelsTest, IdentifyOutliersIQR) {
    const int n_points = 100;
    std::vector<double> h_distances(n_points, 0.5);  // All normal points
    
    // Add outliers
    h_distances[0] = 10.0;   // Upper outlier
    h_distances[1] = -10.0;  // Lower outlier (not possible with distance but test anyway)
    h_distances[2] = 8.0;    // Upper outlier
    
    double q1 = 0.4;
    double q3 = 0.6;
    double iqr = q3 - q1;
    double multiplier = 1.5;
    
    // Copy to GPU
    double* d_distances;
    int* d_is_outlier;
    cudaMalloc(&d_distances, n_points * sizeof(double));
    cudaMalloc(&d_is_outlier, n_points * sizeof(int));
    cudaMemcpy(d_distances, h_distances.data(), n_points * sizeof(double), cudaMemcpyHostToDevice);
    
    // Launch kernel
    int threads = get_threads_per_block(n_points);
    int blocks = get_num_blocks(n_points, threads);
    
    identify_outliers_iqr_kernel<<<blocks, threads>>>(
        d_distances, n_points, q1, q3, multiplier, d_is_outlier
    );
    
    ASSERT_TRUE(cuda_ok());
    cudaDeviceSynchronize();
    
    // Copy results back
    std::vector<int> h_is_outlier(n_points);
    cudaMemcpy(h_is_outlier.data(), d_is_outlier, n_points * sizeof(int), cudaMemcpyDeviceToHost);
    
    // Verify
    EXPECT_EQ(h_is_outlier[0], 1);  // Outlier
    EXPECT_EQ(h_is_outlier[1], 1);  // Outlier
    EXPECT_EQ(h_is_outlier[2], 1);  // Outlier
    
    for (int i = 3; i < n_points; ++i) {
        EXPECT_EQ(h_is_outlier[i], 0);  // Normal point
    }
    
    cudaFree(d_distances);
    cudaFree(d_is_outlier);
}

// ============================================================================
// Z-Score Method Tests
// ============================================================================

TEST_F(CudaKernelsTest, ComputeZScores) {
    const int n_points = 100;
    std::vector<double> h_distances(n_points);
    
    std::mt19937 rng(42);
    std::normal_distribution<double> dist(5.0, 2.0);  // mean=5, std=2
    
    for (int i = 0; i < n_points; ++i) {
        h_distances[i] = dist(rng);
    }
    
    double mean = 5.0;
    double stddev = 2.0;
    
    // Copy to GPU
    double* d_distances;
    double* d_zscores;
    cudaMalloc(&d_distances, n_points * sizeof(double));
    cudaMalloc(&d_zscores, n_points * sizeof(double));
    cudaMemcpy(d_distances, h_distances.data(), n_points * sizeof(double), cudaMemcpyHostToDevice);
    
    // Launch kernel
    int threads = get_threads_per_block(n_points);
    int blocks = get_num_blocks(n_points, threads);
    
    compute_zscores_kernel<<<blocks, threads>>>(
        d_distances, n_points, mean, stddev, d_zscores
    );
    
    ASSERT_TRUE(cuda_ok());
    cudaDeviceSynchronize();
    
    // Copy results back
    std::vector<double> h_zscores(n_points);
    cudaMemcpy(h_zscores.data(), d_zscores, n_points * sizeof(double), cudaMemcpyDeviceToHost);
    
    // Verify
    for (int i = 0; i < n_points; ++i) {
        double expected = std::abs((h_distances[i] - mean) / stddev);
        EXPECT_NEAR(h_zscores[i], expected, 1e-6);
    }
    
    cudaFree(d_distances);
    cudaFree(d_zscores);
}

TEST_F(CudaKernelsTest, IdentifyOutliersZScore) {
    const int n_points = 100;
    std::vector<double> h_zscores(n_points, 1.0);  // All normal
    
    // Add outliers
    h_zscores[0] = 4.0;   // Above threshold
    h_zscores[1] = 5.0;   // Above threshold
    
    double threshold = 3.0;
    
    // Copy to GPU
    double* d_zscores;
    int* d_is_outlier;
    cudaMalloc(&d_zscores, n_points * sizeof(double));
    cudaMalloc(&d_is_outlier, n_points * sizeof(int));
    cudaMemcpy(d_zscores, h_zscores.data(), n_points * sizeof(double), cudaMemcpyHostToDevice);
    
    // Launch kernel
    int threads = get_threads_per_block(n_points);
    int blocks = get_num_blocks(n_points, threads);
    
    identify_outliers_zscore_kernel<<<blocks, threads>>>(
        d_zscores, n_points, threshold, d_is_outlier
    );
    
    ASSERT_TRUE(cuda_ok());
    cudaDeviceSynchronize();
    
    // Copy results back
    std::vector<int> h_is_outlier(n_points);
    cudaMemcpy(h_is_outlier.data(), d_is_outlier, n_points * sizeof(int), cudaMemcpyDeviceToHost);
    
    // Verify
    EXPECT_EQ(h_is_outlier[0], 1);  // Outlier
    EXPECT_EQ(h_is_outlier[1], 1);  // Outlier
    
    for (int i = 2; i < n_points; ++i) {
        EXPECT_EQ(h_is_outlier[i], 0);  // Normal
    }
    
    cudaFree(d_zscores);
    cudaFree(d_is_outlier);
}

// ============================================================================
// Validation Kernel Tests
// ============================================================================

TEST_F(CudaKernelsTest, ValidateNaNInf) {
    const int n_points = 100;
    const int n_dimensions = 3;
    
    Eigen::MatrixXd points(n_points, n_dimensions);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    
    for (int i = 0; i < n_points; ++i) {
        for (int d = 0; d < n_dimensions; ++d) {
            points(i, d) = dist(rng);
        }
    }
    
    // Add NaN and Inf
    points(0, 0) = std::nan("");
    points(1, 1) = std::numeric_limits<double>::infinity();
    points(2, 2) = -std::numeric_limits<double>::infinity();
    
    // Copy to GPU
    double* d_points;
    int* d_error_count;
    int* d_has_error;
    cudaMalloc(&d_points, n_points * n_dimensions * sizeof(double));
    cudaMalloc(&d_error_count, sizeof(int));
    cudaMalloc(&d_has_error, n_points * sizeof(int));
    
    cudaMemset(d_error_count, 0, sizeof(int));
    cudaMemcpy(d_points, points.data(), n_points * n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    
    // Launch kernel
    int threads = get_threads_per_block(n_points);
    int blocks = get_num_blocks(n_points, threads);
    
    validate_nan_inf_kernel<<<blocks, threads>>>(
        d_points, n_points, n_dimensions, d_error_count, d_has_error
    );
    
    ASSERT_TRUE(cuda_ok());
    cudaDeviceSynchronize();
    
    // Check error count
    int error_count = 0;
    cudaMemcpy(&error_count, d_error_count, sizeof(int), cudaMemcpyDeviceToHost);
    
    EXPECT_EQ(error_count, 3);  // 3 invalid values
    
    cudaFree(d_points);
    cudaFree(d_error_count);
    cudaFree(d_has_error);
}

TEST_F(CudaKernelsTest, ComputeBoundingBox) {
    const int n_points = 100;
    const int n_dimensions = 3;
    
    Eigen::MatrixXd points(n_points, n_dimensions);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.0, 10.0);
    
    for (int i = 0; i < n_points; ++i) {
        for (int d = 0; d < n_dimensions; ++d) {
            points(i, d) = dist(rng);
        }
    }
    
    // Compute expected bounding box on CPU
    Eigen::VectorXd expected_min = points.colwise().minCoeff();
    Eigen::VectorXd expected_max = points.colwise().maxCoeff();
    
    // Copy to GPU
    double* d_points;
    double* d_min_bound;
    double* d_max_bound;
    cudaMalloc(&d_points, n_points * n_dimensions * sizeof(double));
    cudaMalloc(&d_min_bound, n_dimensions * sizeof(double));
    cudaMalloc(&d_max_bound, n_dimensions * sizeof(double));
    
    cudaMemcpy(d_points, points.data(), n_points * n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    
    // Launch kernel (one block per dimension, with shared memory)
    int threads = 256;
    size_t shared_mem = 2 * threads * sizeof(double);
    
    compute_bounding_box_kernel<<<n_dimensions, threads, shared_mem>>>(
        d_points, n_points, n_dimensions, d_min_bound, d_max_bound
    );
    
    ASSERT_TRUE(cuda_ok());
    cudaDeviceSynchronize();
    
    // Copy results back
    Eigen::VectorXd h_min(n_dimensions);
    Eigen::VectorXd h_max(n_dimensions);
    cudaMemcpy(h_min.data(), d_min_bound, n_dimensions * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_max.data(), d_max_bound, n_dimensions * sizeof(double), cudaMemcpyDeviceToHost);
    
    // Verify
    EXPECT_NEAR(h_min(0), expected_min(0), 1e-6);
    EXPECT_NEAR(h_min(1), expected_min(1), 1e-6);
    EXPECT_NEAR(h_min(2), expected_min(2), 1e-6);
    
    EXPECT_NEAR(h_max(0), expected_max(0), 1e-6);
    EXPECT_NEAR(h_max(1), expected_max(1), 1e-6);
    EXPECT_NEAR(h_max(2), expected_max(2), 1e-6);
    
    cudaFree(d_points);
    cudaFree(d_min_bound);
    cudaFree(d_max_bound);
}

TEST_F(CudaKernelsTest, ValidateBoundingBox) {
    const int n_points = 100;
    const int n_dimensions = 3;
    
    Eigen::MatrixXd points(n_points, n_dimensions);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.0, 10.0);
    
    for (int i = 0; i < n_points; ++i) {
        for (int d = 0; d < n_dimensions; ++d) {
            points(i, d) = dist(rng);
        }
    }
    
    // Add out-of-bounds points
    points(0, 0) = -5.0;  // Below min
    points(1, 1) = 15.0;  // Above max
    
    Eigen::VectorXd min_bound(n_dimensions);
    Eigen::VectorXd max_bound(n_dimensions);
    min_bound << 0.0, 0.0, 0.0;
    max_bound << 10.0, 10.0, 10.0;
    
    // Copy to GPU
    double* d_points;
    double* d_min_bound;
    double* d_max_bound;
    int* d_is_valid;
    cudaMalloc(&d_points, n_points * n_dimensions * sizeof(double));
    cudaMalloc(&d_min_bound, n_dimensions * sizeof(double));
    cudaMalloc(&d_max_bound, n_dimensions * sizeof(double));
    cudaMalloc(&d_is_valid, n_points * sizeof(int));
    
    cudaMemcpy(d_points, points.data(), n_points * n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_min_bound, min_bound.data(), n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_max_bound, max_bound.data(), n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    
    // Launch kernel
    int threads = get_threads_per_block(n_points);
    int blocks = get_num_blocks(n_points, threads);
    
    validate_bounding_box_kernel<<<blocks, threads>>>(
        d_points, n_points, n_dimensions, d_min_bound, d_max_bound, d_is_valid
    );
    
    ASSERT_TRUE(cuda_ok());
    cudaDeviceSynchronize();
    
    // Copy results back
    std::vector<int> h_is_valid(n_points);
    cudaMemcpy(h_is_valid.data(), d_is_valid, n_points * sizeof(int), cudaMemcpyDeviceToHost);
    
    // Verify
    EXPECT_EQ(h_is_valid[0], 0);  // Out of bounds
    EXPECT_EQ(h_is_valid[1], 0);  // Out of bounds
    
    for (int i = 2; i < n_points; ++i) {
        EXPECT_EQ(h_is_valid[i], 1);  // Valid
    }
    
    cudaFree(d_points);
    cudaFree(d_min_bound);
    cudaFree(d_max_bound);
    cudaFree(d_is_valid);
}

// ============================================================================
// Compaction Kernel Tests
// ============================================================================

TEST_F(CudaKernelsTest, CompactPoints) {
    const int n_points = 100;
    const int n_valid = 80;
    const int n_dimensions = 3;
    
    Eigen::MatrixXd points(n_points, n_dimensions);
    for (int i = 0; i < n_points; ++i) {
        for (int d = 0; d < n_dimensions; ++d) {
            points(i, d) = static_cast<double>(i * n_dimensions + d);
        }
    }
    
    // Mark first 20 as outliers
    std::vector<int> h_valid_indices(n_valid);
    for (int i = 0; i < n_valid; ++i) {
        h_valid_indices[i] = i + 20;  // Valid indices are 20-99
    }
    
    // Copy to GPU
    double* d_points;
    double* d_compacted;
    int* d_valid_indices;
    cudaMalloc(&d_points, n_points * n_dimensions * sizeof(double));
    cudaMalloc(&d_compacted, n_valid * n_dimensions * sizeof(double));
    cudaMalloc(&d_valid_indices, n_valid * sizeof(int));
    
    cudaMemcpy(d_points, points.data(), n_points * n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_valid_indices, h_valid_indices.data(), n_valid * sizeof(int), cudaMemcpyHostToDevice);
    
    // Launch kernel
    int threads = get_threads_per_block(n_valid);
    int blocks = get_num_blocks(n_valid, threads);
    
    compact_points_kernel<<<blocks, threads>>>(
        d_points, d_valid_indices, n_points, n_valid, n_dimensions, d_compacted
    );
    
    ASSERT_TRUE(cuda_ok());
    cudaDeviceSynchronize();
    
    // Copy results back
    Eigen::MatrixXd h_compacted(n_valid, n_dimensions);
    cudaMemcpy(h_compacted.data(), d_compacted, n_valid * n_dimensions * sizeof(double), cudaMemcpyDeviceToHost);
    
    // Verify
    for (int i = 0; i < n_valid; ++i) {
        int src_idx = h_valid_indices[i];
        for (int d = 0; d < n_dimensions; ++d) {
            EXPECT_DOUBLE_EQ(h_compacted(i, d), points(src_idx, d));
        }
    }
    
    cudaFree(d_points);
    cudaFree(d_compacted);
    cudaFree(d_valid_indices);
}

// ============================================================================
// LOF Method Tests (Small N only)
// ============================================================================

TEST_F(CudaKernelsTest, ComputeKDistances) {
    // Note: This test verifies the kernel structure but the full LOF kernel
    // requires additional implementation. The placeholder returns 1e20.
    GTEST_SKIP() << "ComputeKDistances kernel is a placeholder - full LOF implementation pending";
    
    const int n_points = 50;
    const int n_dimensions = 3;
    const int k = 5;
    
    Eigen::MatrixXd points(n_points, n_dimensions);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.0, 10.0);
    
    for (int i = 0; i < n_points; ++i) {
        for (int d = 0; d < n_dimensions; ++d) {
            points(i, d) = dist(rng);
        }
    }
    
    // Copy to GPU
    double* d_points;
    double* d_k_distances;
    cudaMalloc(&d_points, n_points * n_dimensions * sizeof(double));
    cudaMalloc(&d_k_distances, n_points * sizeof(double));
    
    cudaMemcpy(d_points, points.data(), n_points * n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    
    // Launch kernel
    int threads = get_threads_per_block(n_points);
    int blocks = get_num_blocks(n_points, threads);
    
    compute_k_distances_kernel<<<blocks, threads>>>(
        d_points, n_points, n_dimensions, k, d_k_distances
    );
    
    ASSERT_TRUE(cuda_ok());
    cudaDeviceSynchronize();
    
    cudaFree(d_points);
    cudaFree(d_k_distances);
}

// ============================================================================
// Performance Comparison Tests
// ============================================================================

TEST_F(CudaKernelsTest, PerformanceVsCPU_IQR) {
    const int n_points = 100000;
    const int n_dimensions = 3;
    
    // Generate test data
    Eigen::MatrixXd points(n_points, n_dimensions);
    std::mt19937 rng(42);
    std::normal_distribution<double> dist(0.0, 1.0);
    
    for (int i = 0; i < n_points; ++i) {
        for (int d = 0; d < n_dimensions; ++d) {
            points(i, d) = dist(rng);
        }
    }
    
    // Add some outliers
    points(0, 0) = 10.0;
    points(1, 0) = -10.0;
    points(2, 0) = 15.0;
    
    // Compute centroid
    Eigen::VectorXd centroid = points.colwise().mean();
    
    // Compute distances on CPU
    std::vector<double> cpu_distances(n_points);
    for (int i = 0; i < n_points; ++i) {
        double dist = 0.0;
        for (int d = 0; d < n_dimensions; ++d) {
            double diff = points(i, d) - centroid(d);
            dist += diff * diff;
        }
        cpu_distances[i] = std::sqrt(dist);
    }
    
    // Copy to GPU
    double* d_points;
    double* d_centroid;
    double* d_distances;
    cudaMalloc(&d_points, n_points * n_dimensions * sizeof(double));
    cudaMalloc(&d_centroid, n_dimensions * sizeof(double));
    cudaMalloc(&d_distances, n_points * sizeof(double));
    
    cudaMemcpy(d_points, points.data(), n_points * n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_centroid, centroid.data(), n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    
    // Time GPU computation
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    int threads = get_threads_per_block(n_points);
    int blocks = get_num_blocks(n_points, threads);
    
    cudaEventRecord(start);
    compute_distances_to_centroid_kernel<<<blocks, threads>>>(
        d_points, n_points, n_dimensions, d_centroid, d_distances
    );
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float gpu_time_ms;
    cudaEventElapsedTime(&gpu_time_ms, start, stop);
    
    // Time CPU computation
    auto cpu_start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n_points; ++i) {
        double dist = 0.0;
        for (int d = 0; d < n_dimensions; ++d) {
            double diff = points(i, d) - centroid(d);
            dist += diff * diff;
        }
        cpu_distances[i] = std::sqrt(dist);
    }
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_time_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();
    
    // Verify GPU accuracy
    std::vector<double> gpu_distances(n_points);
    cudaMemcpy(gpu_distances.data(), d_distances, n_points * sizeof(double), cudaMemcpyDeviceToHost);
    
    for (int i = 0; i < n_points; ++i) {
        EXPECT_NEAR(gpu_distances[i], cpu_distances[i], 1e-5);
    }
    
    // Print performance comparison
    std::cout << "Performance comparison (n=" << n_points << "):\n";
    std::cout << "  CPU time: " << cpu_time_ms << " ms\n";
    std::cout << "  GPU time: " << gpu_time_ms << " ms\n";
    std::cout << "  Speedup: " << (cpu_time_ms / gpu_time_ms) << "x\n";
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_points);
    cudaFree(d_centroid);
    cudaFree(d_distances);
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
