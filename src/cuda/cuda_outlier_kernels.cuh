/**
 * @file cuda_outlier_kernels.cuh
 * @brief CUDA kernels declarations for outlier detection and removal
 * @author Generated for Step 1.1 CUDA acceleration
 * @date 2026-02-05
 */

#ifndef CUDA_OUTLIER_KERNELS_CUH
#define CUDA_OUTLIER_KERNELS_CUH

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>
#include <thrust/sequence.h>
#include <vector>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace cuda_preprocessing {

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * @brief Check CUDA error and throw exception if failed
 */
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            throw std::runtime_error(std::string("CUDA error: ") + \
                                     cudaGetErrorString(err)); \
        } \
    } while (0)

/**
 * @brief Get number of threads per block for optimal occupancy
 */
inline int get_threads_per_block(int n, int max_threads = 256) {
    int threads = std::min(n, max_threads);
    while (n % threads != 0) {
        threads--;
    }
    return std::max(threads, 1);
}

/**
 * @brief Get number of blocks
 */
inline int get_num_blocks(int n, int threads_per_block) {
    return (n + threads_per_block - 1) / threads_per_block;
}

// ============================================================================
// IQR Method Kernels - Declarations
// ============================================================================

__global__ void compute_distances_to_centroid_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    const double* centroid,
    double* distances
);

cudaError_t compute_statistics(
    const double* distances,
    int n_points,
    double& mean,
    double& stddev,
    double& min_val,
    double& max_val,
    double& q1,
    double& q3,
    double& iqr
);

__global__ void identify_outliers_iqr_kernel(
    const double* distances,
    int n_points,
    double q1,
    double q3,
    double iqr_multiplier,
    int* is_outlier
);

// ============================================================================
// Z-Score Method Kernels - Declarations
// ============================================================================

__global__ void compute_zscores_kernel(
    const double* distances,
    int n_points,
    double mean,
    double stddev,
    double* zscores
);

__global__ void identify_outliers_zscore_kernel(
    const double* zscores,
    int n_points,
    double threshold,
    int* is_outlier
);

// ============================================================================
// LOF Method Kernels - Declarations
// ============================================================================

__global__ void compute_k_distances_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    int k,
    double* k_distances
);

__global__ void compute_reachability_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    const double* k_distances,
    int k,
    double* reachability
);

__global__ void compute_lrd_kernel(
    const double* reachability,
    const double* k_distances,
    int n_points,
    int k,
    double* lrd
);

__global__ void compute_lof_kernel(
    const double* lrd,
    const double* k_distances,
    int n_points,
    int k,
    double* lof_scores
);

__global__ void identify_outliers_lof_kernel(
    const double* lof_scores,
    int n_points,
    double threshold,
    int* is_outlier
);

// ============================================================================
// Compaction Kernels - Declarations
// ============================================================================

__global__ void compact_points_kernel(
    const double* points,
    const int* valid_indices,
    int n_points,
    int n_valid,
    int n_dimensions,
    double* compacted_points
);

// ============================================================================
// Validation Kernels - Declarations
// ============================================================================

__global__ void validate_nan_inf_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    int* error_count,
    int* has_error
);

__global__ void compute_bounding_box_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    double* min_bound,
    double* max_bound
);

__global__ void validate_bounding_box_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    const double* min_bound,
    const double* max_bound,
    int* is_valid
);

// ============================================================================
// Result Structure
// ============================================================================

/**
 * @brief Result of CUDA outlier removal
 */
struct CudaOutlierRemovalResult {
    thrust::device_vector<double> filtered_points;
    thrust::device_vector<double> filtered_normals;
    thrust::device_vector<int> valid_indices;
    size_t removed_count = 0;
    double preprocessing_time_ms = 0.0;
    bool success = false;
    std::string error_message;

    // Statistics
    struct Statistics {
        double mean_distance = 0.0;
        double stddev_distance = 0.0;
        double min_distance = 0.0;
        double max_distance = 0.0;
        double q1_distance = 0.0;
        double q3_distance = 0.0;
        double iqr = 0.0;
    } statistics;
};

/**
 * @brief Method used for outlier detection
 */
enum class CudaOutlierMethod {
    IQR,
    Z_SCORE,
    LOF
};

/**
 * @brief Configuration for CUDA outlier removal
 */
struct CudaOutlierConfig {
    bool enable_outlier_removal = true;
    CudaOutlierMethod method = CudaOutlierMethod::IQR;
    
    // IQR parameters
    double iqr_multiplier = 1.5;
    
    // Z-score parameters
    double z_threshold = 3.0;
    
    // LOF parameters
    int lof_k = 5;
    double lof_threshold = 1.5;
    
    // GPU settings
    int max_threads_per_block = 256;
    bool use_async = true;
};

} // namespace cuda_preprocessing

#endif // CUDA_OUTLIER_KERNELS_CUH
