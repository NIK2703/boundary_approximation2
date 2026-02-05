/**
 * @file cuda_outlier_remover.cu
 * @brief CUDA outlier remover implementation
 * @author Generated for Step 1.1 CUDA
 * @date 2026-02-05
 */

#include "cuda_outlier_remover.cuh"
#include "cuda_outlier_kernels.cuh"
#include <iostream>
#include <chrono>
#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/count.h>
#include <thrust/sequence.h>

namespace cuda_preprocessing {

// ============================================================================
// CudaOutlierRemover Implementation
// ============================================================================

CudaOutlierRemover::CudaOutlierRemover(const CudaOutlierRemoverConfig& config)
    : config_(config) {}

CudaOutlierRemover::~CudaOutlierRemover() {
    // CUDA context cleanup is automatic
}

bool CudaOutlierRemover::init_cuda() {
    if (cuda_initialized_) return true;
    
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess) {
        last_error_ = "No CUDA devices available: " + std::string(cudaGetErrorString(err));
        return false;
    }
    
    if (device_count == 0) {
        last_error_ = "No CUDA devices found";
        return false;
    }
    
    err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        last_error_ = "Failed to set CUDA device: " + std::string(cudaGetErrorString(err));
        return false;
    }
    
    cuda_initialized_ = true;
    return true;
}

void CudaOutlierRemover::compact_points(
    const double* d_points,
    const int* d_is_outlier,
    int n_points,
    int n_dimensions,
    double* d_compacted,
    int* d_valid_indices,
    int* n_valid
) {
    // First pass: count valid points
    thrust::device_vector<int> is_outlier_vec(n_points);
    thrust::copy(d_is_outlier, d_is_outlier + n_points, is_outlier_vec.begin());
    
    int valid_count = thrust::count(is_outlier_vec.begin(), is_outlier_vec.end(), 0);
    *n_valid = valid_count;
    
    if (valid_count == 0) return;
    
    // Second pass: compact
    int threads = config_.threads_per_block;
    int blocks = (n_points + threads - 1) / threads;
    
    compact_points_kernel<<<blocks, threads>>>(
        d_points, d_valid_indices, n_points, valid_count, n_dimensions, d_compacted
    );
    
    cudaDeviceSynchronize();
}

GpuOutlierRemovalResult CudaOutlierRemover::remove_iqr(
    const double* d_points,
    int n_points,
    int n_dimensions
) {
    GpuOutlierRemovalResult result;
    auto start = std::chrono::high_resolution_clock::now();
    
    // Step 1: Compute centroid
    thrust::device_vector<double> d_points_vec(n_points * n_dimensions);
    thrust::copy(d_points, d_points + n_points * n_dimensions, d_points_vec.begin());
    
    Eigen::VectorXd centroid(n_dimensions);
    for (int d = 0; d < n_dimensions; ++d) {
        centroid(d) = thrust::reduce(
            d_points_vec.begin() + d,
            d_points_vec.begin() + (n_points * n_dimensions),
            0.0,
            thrust::plus<double>()
        ) / n_points;
    }
    
    // Step 2: Compute distances to centroid
    thrust::device_vector<double> d_distances(n_points);
    thrust::device_vector<double> d_centroid_vec = thrust::device_vector<double>(centroid.data(), centroid.data() + n_dimensions);
    
    // Launch distance computation kernel
    int threads = config_.threads_per_block;
    int blocks = (n_points + threads - 1) / threads;
    
    compute_distances_to_centroid_kernel<<<blocks, threads>>>(
        d_points, n_points, n_dimensions, thrust::raw_pointer_cast(d_centroid_vec.data()), 
        thrust::raw_pointer_cast(d_distances.data())
    );
    
    cudaDeviceSynchronize();
    
    // Step 3: Compute statistics (sort on CPU for simplicity)
    std::vector<double> h_distances(n_points);
    thrust::copy(d_distances.begin(), d_distances.end(), h_distances.begin());
    
    std::sort(h_distances.begin(), h_distances.end());
    
    double q1 = h_distances[n_points / 4];
    double q3 = h_distances[3 * n_points / 4];
    double iqr = q3 - q1;
    
    result.statistics.q1_distance = q1;
    result.statistics.q3_distance = q3;
    result.statistics.iqr = iqr;
    
    // Step 4: Identify outliers
    thrust::device_vector<int> d_is_outlier(n_points, 0);
    
    identify_outliers_iqr_kernel<<<blocks, threads>>>(
        thrust::raw_pointer_cast(d_distances.data()),
        n_points, q1, q3, config_.iqr_multiplier,
        thrust::raw_pointer_cast(d_is_outlier.data())
    );
    
    cudaDeviceSynchronize();
    
    // Step 5: Compact
    int* d_valid_indices;
    double* d_compacted;
    int n_valid;
    
    cudaMalloc(&d_valid_indices, n_points * sizeof(int));
    cudaMalloc(&d_compacted, n_points * n_dimensions * sizeof(double));
    
    compact_points(
        d_points,
        thrust::raw_pointer_cast(d_is_outlier.data()),
        n_points, n_dimensions,
        d_compacted, d_valid_indices, &n_valid
    );
    
    // Copy results
    result.valid_indices.resize(n_valid);
    cudaMemcpy(result.valid_indices.data(), d_valid_indices, n_valid * sizeof(int), cudaMemcpyDeviceToHost);
    
    result.filtered_points.resize(n_valid, n_dimensions);
    cudaMemcpy(result.filtered_points.data(), d_compacted, n_valid * n_dimensions * sizeof(double), cudaMemcpyDeviceToHost);
    
    result.removed_count = n_points - n_valid;
    result.success = true;
    
    cudaFree(d_valid_indices);
    cudaFree(d_compacted);
    
    auto end = std::chrono::high_resolution_clock::now();
    result.processing_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    return result;
}

GpuOutlierRemovalResult CudaOutlierRemover::remove_zscore(
    const double* d_points,
    int n_points,
    int n_dimensions
) {
    GpuOutlierRemovalResult result;
    auto start = std::chrono::high_resolution_clock::now();
    
    // Step 1: Compute centroid
    thrust::device_vector<double> d_points_vec(n_points * n_dimensions);
    thrust::copy(d_points, d_points + n_points * n_dimensions, d_points_vec.begin());
    
    Eigen::VectorXd centroid(n_dimensions);
    for (int d = 0; d < n_dimensions; ++d) {
        centroid(d) = thrust::reduce(
            d_points_vec.begin() + d,
            d_points_vec.begin() + (n_points * n_dimensions),
            0.0,
            thrust::plus<double>()
        ) / n_points;
    }
    
    // Step 2: Compute distances to centroid
    thrust::device_vector<double> d_distances(n_points);
    thrust::device_vector<double> d_centroid_vec = thrust::device_vector<double>(centroid.data(), centroid.data() + n_dimensions);
    
    int threads = config_.threads_per_block;
    int blocks = (n_points + threads - 1) / threads;
    
    compute_distances_to_centroid_kernel<<<blocks, threads>>>(
        d_points, n_points, n_dimensions, thrust::raw_pointer_cast(d_centroid_vec.data()), 
        thrust::raw_pointer_cast(d_distances.data())
    );
    
    cudaDeviceSynchronize();
    
    // Step 3: Compute mean and stddev on CPU
    std::vector<double> h_distances(n_points);
    thrust::copy(d_distances.begin(), d_distances.end(), h_distances.begin());
    
    double mean = 0.0, sq_sum = 0.0;
    for (double d : h_distances) {
        mean += d;
        sq_sum += d * d;
    }
    mean /= n_points;
    double stddev = std::sqrt(sq_sum / n_points - mean * mean);
    
    result.statistics.mean_distance = mean;
    result.statistics.stddev_distance = stddev;
    
    // Step 4: Compute z-scores
    thrust::device_vector<double> d_zscores(n_points);
    
    compute_zscores_kernel<<<blocks, threads>>>(
        thrust::raw_pointer_cast(d_distances.data()),
        n_points, mean, stddev,
        thrust::raw_pointer_cast(d_zscores.data())
    );
    
    cudaDeviceSynchronize();
    
    // Step 5: Identify outliers
    thrust::device_vector<int> d_is_outlier(n_points, 0);
    
    identify_outliers_zscore_kernel<<<blocks, threads>>>(
        thrust::raw_pointer_cast(d_zscores.data()),
        n_points, config_.z_threshold,
        thrust::raw_pointer_cast(d_is_outlier.data())
    );
    
    cudaDeviceSynchronize();
    
    // Step 6: Compact
    int* d_valid_indices;
    double* d_compacted;
    int n_valid;
    
    cudaMalloc(&d_valid_indices, n_points * sizeof(int));
    cudaMalloc(&d_compacted, n_points * n_dimensions * sizeof(double));
    
    compact_points(
        d_points,
        thrust::raw_pointer_cast(d_is_outlier.data()),
        n_points, n_dimensions,
        d_compacted, d_valid_indices, &n_valid
    );
    
    // Copy results
    result.valid_indices.resize(n_valid);
    cudaMemcpy(result.valid_indices.data(), d_valid_indices, n_valid * sizeof(int), cudaMemcpyDeviceToHost);
    
    result.filtered_points.resize(n_valid, n_dimensions);
    cudaMemcpy(result.filtered_points.data(), d_compacted, n_valid * n_dimensions * sizeof(double), cudaMemcpyDeviceToHost);
    
    result.removed_count = n_points - n_valid;
    result.success = true;
    
    cudaFree(d_valid_indices);
    cudaFree(d_compacted);
    
    auto end = std::chrono::high_resolution_clock::now();
    result.processing_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    return result;
}

GpuOutlierRemovalResult CudaOutlierRemover::remove_lof(
    const double* d_points,
    int n_points,
    int n_dimensions
) {
    GpuOutlierRemovalResult result;
    
    if (n_points > config_.max_points_for_lof) {
        result.error_message = "LOF method limited to " + std::to_string(config_.max_points_for_lof) + 
                               " points, got " + std::to_string(n_points);
        return result;
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    int k = std::min(config_.lof_k, n_points - 1);
    
    // Step 1: Compute k-distances
    thrust::device_vector<double> d_k_distances(n_points);
    
    int threads = config_.threads_per_block;
    int blocks = (n_points + threads - 1) / threads;
    
    compute_k_distances_kernel<<<blocks, threads>>>(
        d_points, n_points, n_dimensions, k,
        thrust::raw_pointer_cast(d_k_distances.data())
    );
    
    cudaDeviceSynchronize();
    
    // Step 2: Compute reachability distances (O(n^2) - limited by memory)
    size_t reachability_size = static_cast<size_t>(n_points) * n_points;
    if (reachability_size > 100000000) {  // Limit to 100M elements
        result.error_message = "LOF matrix too large: " + std::to_string(reachability_size);
        return result;
    }
    
    thrust::device_vector<double> d_reachability(reachability_size);
    
    dim3 grid_dim(threads, n_points);
    compute_reachability_kernel<<<grid_dim, threads>>>(
        d_points, n_points, n_dimensions,
        thrust::raw_pointer_cast(d_k_distances.data()), k,
        thrust::raw_pointer_cast(d_reachability.data())
    );
    
    cudaDeviceSynchronize();
    
    // Step 3: Compute LRD
    thrust::device_vector<double> d_lrd(n_points);
    
    compute_lrd_kernel<<<blocks, threads>>>(
        thrust::raw_pointer_cast(d_reachability.data()),
        thrust::raw_pointer_cast(d_k_distances.data()),
        n_points, k,
        thrust::raw_pointer_cast(d_lrd.data())
    );
    
    cudaDeviceSynchronize();
    
    // Step 4: Compute LOF scores
    thrust::device_vector<double> d_lof_scores(n_points);
    
    compute_lof_kernel<<<blocks, threads>>>(
        thrust::raw_pointer_cast(d_lrd.data()),
        thrust::raw_pointer_cast(d_k_distances.data()),
        n_points, k,
        thrust::raw_pointer_cast(d_lof_scores.data())
    );
    
    cudaDeviceSynchronize();
    
    // Step 5: Identify outliers
    thrust::device_vector<int> d_is_outlier(n_points, 0);
    
    identify_outliers_lof_kernel<<<blocks, threads>>>(
        thrust::raw_pointer_cast(d_lof_scores.data()),
        n_points, config_.lof_threshold,
        thrust::raw_pointer_cast(d_is_outlier.data())
    );
    
    cudaDeviceSynchronize();
    
    // Step 6: Compact
    int* d_valid_indices;
    double* d_compacted;
    int n_valid;
    
    cudaMalloc(&d_valid_indices, n_points * sizeof(int));
    cudaMalloc(&d_compacted, n_points * n_dimensions * sizeof(double));
    
    compact_points(
        d_points,
        thrust::raw_pointer_cast(d_is_outlier.data()),
        n_points, n_dimensions,
        d_compacted, d_valid_indices, &n_valid
    );
    
    // Copy results
    result.valid_indices.resize(n_valid);
    cudaMemcpy(result.valid_indices.data(), d_valid_indices, n_valid * sizeof(int), cudaMemcpyDeviceToHost);
    
    result.filtered_points.resize(n_valid, n_dimensions);
    cudaMemcpy(result.filtered_points.data(), d_compacted, n_valid * n_dimensions * sizeof(double), cudaMemcpyDeviceToHost);
    
    result.removed_count = n_points - n_valid;
    result.success = true;
    
    cudaFree(d_valid_indices);
    cudaFree(d_compacted);
    
    auto end = std::chrono::high_resolution_clock::now();
    result.processing_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    return result;
}

GpuOutlierRemovalResult CudaOutlierRemover::remove(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    GpuOutlierRemovalResult result;
    
    if (!init_cuda()) {
        result.error_message = last_error_;
        return result;
    }
    
    int n_points = static_cast<int>(points.rows());
    int n_dimensions = static_cast<int>(points.cols());
    
    // Allocate device memory
    double* d_points;
    cudaMalloc(&d_points, n_points * n_dimensions * sizeof(double));
    cudaMemcpy(d_points, points.data(), n_points * n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    
    // Call appropriate method
    switch (config_.method) {
        case CudaOutlierMethod::IQR:
            result = remove_iqr(d_points, n_points, n_dimensions);
            break;
        case CudaOutlierMethod::Z_SCORE:
            result = remove_zscore(d_points, n_points, n_dimensions);
            break;
        case CudaOutlierMethod::LOF:
            result = remove_lof(d_points, n_points, n_dimensions);
            break;
        default:
            result.error_message = "Unknown method";
    }
    
    // Handle normals if present and successful
    if (result.success && normals.rows() > 0) {
        int n_normals = static_cast<int>(normals.rows());
        if (n_normals == n_points) {
            // Compact normals using the same valid indices
            result.filtered_normals.resize(result.valid_indices.size(), normals.cols());
            for (size_t i = 0; i < result.valid_indices.size(); ++i) {
                result.filtered_normals.row(i) = normals.row(result.valid_indices[i]);
            }
        }
    }
    
    cudaFree(d_points);
    
    return result;
}

GpuOutlierRemovalResult CudaOutlierRemover::remove_points(const Eigen::MatrixXd& points) {
    Eigen::MatrixXd empty_normals(0, points.cols());
    return remove(points, empty_normals);
}

} // namespace cuda_preprocessing
