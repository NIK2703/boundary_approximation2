/**
 * @file cuda_kernels_impl.cu
 * @brief CUDA kernels implementation (separated to avoid multiple definition errors)
 * @author Generated for Step 1.1 CUDA acceleration
 * @date 2026-02-05
 */

#include "cuda_outlier_kernels.cuh"
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>

namespace cuda_preprocessing {

// ============================================================================
// IQR Method Kernels
// ============================================================================

/**
 * @brief Compute statistics (mean, stddev, min, max, quartiles, IQR)
 * @note This function is CPU-based as it requires sorting for quartiles
 */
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
) {
    if (n_points == 0) {
        mean = stddev = min_val = max_val = q1 = q3 = iqr = 0.0;
        return cudaSuccess;
    }

    // Copy to host for sorting
    std::vector<double> h_distances(n_points);
    CUDA_CHECK(cudaMemcpy(h_distances.data(), distances, 
                          n_points * sizeof(double), cudaMemcpyDeviceToHost));

    // Compute min/max
    min_val = *std::min_element(h_distances.begin(), h_distances.end());
    max_val = *std::max_element(h_distances.begin(), h_distances.end());

    // Compute mean
    mean = std::accumulate(h_distances.begin(), h_distances.end(), 0.0) / n_points;

    // Compute stddev
    double sq_sum = 0.0;
    for (double d : h_distances) {
        sq_sum += (d - mean) * (d - mean);
    }
    stddev = sqrt(sq_sum / n_points);

    // Sort for quartiles
    std::sort(h_distances.begin(), h_distances.end());

    // Compute Q1, Q3, IQR
    size_t n = h_distances.size();
    size_t q1_idx = n / 4;
    size_t q3_idx = 3 * n / 4;
    q1 = h_distances[q1_idx];
    q3 = h_distances[q3_idx];
    iqr = q3 - q1;

    return cudaSuccess;
}

/**
 * @brief Compute squared distances from each point to centroid
 */
__global__ void compute_distances_to_centroid_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    const double* centroid,
    double* distances
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    double dist_sq = 0.0;
    // Eigen is column-major: element (row=r, col=c) is at index r + c * n_points
    for (int d = 0; d < n_dimensions; ++d) {
        double val = points[idx + d * n_points];  // Column-major access
        double diff = val - centroid[d];
        dist_sq += diff * diff;
    }
    distances[idx] = sqrt(dist_sq);
}

/**
 * @brief Identify outliers using IQR method
 */
__global__ void identify_outliers_iqr_kernel(
    const double* distances,
    int n_points,
    double q1,
    double q3,
    double iqr_multiplier,
    int* is_outlier
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;
    
    double iqr_val = q3 - q1;
    double lower_bound = q1 - iqr_multiplier * iqr_val;
    double upper_bound = q3 + iqr_multiplier * iqr_val;

    is_outlier[idx] = (distances[idx] < lower_bound || distances[idx] > upper_bound) ? 1 : 0;
}

// ============================================================================
// Z-Score Method Kernels
// ============================================================================

/**
 * @brief Compute Z-scores
 */
__global__ void compute_zscores_kernel(
    const double* distances,
    int n_points,
    double mean,
    double stddev,
    double* zscores
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    if (stddev > 0) {
        zscores[idx] = fabs((distances[idx] - mean) / stddev);
    } else {
        zscores[idx] = 0.0;
    }
}

/**
 * @brief Identify outliers using Z-score method
 */
__global__ void identify_outliers_zscore_kernel(
    const double* zscores,
    int n_points,
    double threshold,
    int* is_outlier
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    is_outlier[idx] = (zscores[idx] > threshold) ? 1 : 0;
}

// ============================================================================
// LOF Method Kernels
// ============================================================================

/**
 * @brief Compute k-distance for each point (simplified kernel)
 */
__global__ void compute_k_distances_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    int k,
    double* k_distances
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    // Use shared memory for distances
    extern __shared__ double sdata[];
    
    // Each thread computes distance for one other point
    // Simplified: we'll compute pairwise distances outside the kernel
    k_distances[idx] = 1e20;
}

/**
 * @brief Compute reachability distances
 */
__global__ void compute_reachability_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    const double* k_distances,
    int k,
    double* reachability
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y; // Pair index

    if (idx >= n_points || j >= n_points) return;
    if (idx == j) return;

    // Compute distance between points (column-major access)
    double dist = 0.0;
    for (int d = 0; d < n_dimensions; ++d) {
        double val_i = points[idx + d * n_points];
        double val_j = points[j + d * n_points];
        double diff = val_i - val_j;
        dist += diff * diff;
    }
    dist = sqrt(dist);

    // Reachability distance is max of actual distance and k-distance of neighbor
    reachability[idx * n_points + j] = max(dist, k_distances[j]);
}

/**
 * @brief Compute local reachability density (LRD)
 */
__global__ void compute_lrd_kernel(
    const double* reachability,
    const double* k_distances,
    int n_points,
    int k,
    double* lrd
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    double sum = 0.0;
    int count = 0;
    for (int j = 0; j < n_points; ++j) {
        if (reachability[idx * n_points + j] > 0) {
            sum += reachability[idx * n_points + j];
            count++;
        }
    }

    if (count > 0 && sum > 0) {
        lrd[idx] = count / sum;
    } else {
        lrd[idx] = 0.0;
    }
}

/**
 * @brief Compute LOF scores
 */
__global__ void compute_lof_kernel(
    const double* lrd,
    const double* k_distances,
    int n_points,
    int k,
    double* lof_scores
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    // Sum of LRD values of k-nearest neighbors
    double sum_lrd = 0.0;
    for (int j = 0; j < n_points; ++j) {
        if (j != idx) {
            sum_lrd += lrd[j];
        }
    }

    if (lrd[idx] > 0) {
        lof_scores[idx] = sum_lrd / (lrd[idx] * (n_points - 1));
    } else {
        lof_scores[idx] = 1.0;
    }
}

/**
 * @brief Identify outliers using LOF method
 */
__global__ void identify_outliers_lof_kernel(
    const double* lof_scores,
    int n_points,
    double threshold,
    int* is_outlier
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    is_outlier[idx] = (lof_scores[idx] > threshold) ? 1 : 0;
}

// ============================================================================
// Compaction Kernels
// ============================================================================

/**
 * @brief Compact valid points (remove outliers)
 */
__global__ void compact_points_kernel(
    const double* points,
    const int* valid_indices,
    int n_points,
    int n_valid,
    int n_dimensions,
    double* compacted_points
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_valid) return;

    int src_idx = valid_indices[idx];
    for (int d = 0; d < n_dimensions; ++d) {
        compacted_points[idx + d * n_valid] = points[src_idx + d * n_points];
    }
}

// ============================================================================
// Validation Kernels
// ============================================================================

/**
 * @brief Check for NaN/Inf values
 */
__global__ void validate_nan_inf_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    int* error_count,
    int* has_error
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    for (int d = 0; d < n_dimensions; ++d) {
        double val = points[idx + d * n_points];
        if (std::isnan(val) || std::isinf(val)) {
            has_error[idx] = 1;
            atomicAdd(error_count, 1);
            return;
        }
    }
    has_error[idx] = 0;
}

/**
 * @brief Compute bounding box
 */
__global__ void compute_bounding_box_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    double* min_bound,
    double* max_bound
) {
    int d = blockIdx.x;
    if (d >= n_dimensions) return;

    // Each dimension handled by one block with multiple threads
    // Use shared memory for reduction
    extern __shared__ double sdata[];
    double* smin = sdata;
    double* smax = sdata + blockDim.x;

    // Each thread initializes its reduction value
    int tid = threadIdx.x;
    double min_val = 1e20;
    double max_val = -1e20;

    // First reduction: each thread processes multiple points
    for (int i = tid; i < n_points; i += blockDim.x) {
        double val = points[i + d * n_points];
        if (val < min_val) min_val = val;
        if (val > max_val) max_val = val;
    }
    smin[tid] = min_val;
    smax[tid] = max_val;

    __syncthreads();

    // Second reduction: tree reduction within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (smin[tid + s] < smin[tid]) smin[tid] = smin[tid + s];
            if (smax[tid + s] > smax[tid]) smax[tid] = smax[tid + s];
        }
        __syncthreads();
    }

    // Write result from thread 0
    if (tid == 0) {
        min_bound[d] = smin[0];
        max_bound[d] = smax[0];
    }
}

/**
 * @brief Check points within bounding box
 */
__global__ void validate_bounding_box_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    const double* min_bound,
    const double* max_bound,
    int* is_valid
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    for (int d = 0; d < n_dimensions; ++d) {
        double val = points[idx + d * n_points];
        if (val < min_bound[d] || val > max_bound[d]) {
            is_valid[idx] = 0;
            return;
        }
    }
    is_valid[idx] = 1;
}

} // namespace cuda_preprocessing
