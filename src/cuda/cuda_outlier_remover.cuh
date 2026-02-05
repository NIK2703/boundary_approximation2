/**
 * @file cuda_outlier_remover.cuh
 * @brief CUDA-based outlier remover for GPU-accelerated preprocessing
 * @author Generated for Step 1.1 CUDA
 * @date 2026-02-05
 */

#ifndef CUDA_OUTLIER_REMOVER_CUH
#define CUDA_OUTLIER_REMOVER_CUH

#include "cuda_outlier_kernels.cuh"
#include <Eigen/Dense>
#include <vector>
#include <string>
#include <memory>

namespace cuda_preprocessing {

/**
 * @brief GPU-based outlier remover result
 */
struct GpuOutlierRemovalResult {
    Eigen::MatrixXd filtered_points;
    Eigen::MatrixXd filtered_normals;
    std::vector<int> valid_indices;
    std::vector<int> removed_indices;
    size_t removed_count = 0;
    double processing_time_ms = 0.0;
    bool success = false;
    std::string error_message;
    
    // Statistics
    CudaOutlierRemovalResult::Statistics statistics;
};

/**
 * @brief Configuration for GPU outlier removal
 */
struct CudaOutlierRemoverConfig {
    bool enable_outlier_removal = true;
    CudaOutlierMethod method = CudaOutlierMethod::IQR;
    
    // IQR parameters
    double iqr_multiplier = 1.5;
    
    // Z-score parameters
    double z_threshold = 3.0;
    
    // LOF parameters (use with caution - O(n^2) memory)
    int lof_k = 5;
    double lof_threshold = 1.5;
    
    // GPU settings
    int threads_per_block = 256;
    size_t max_points_for_lof = 10000;  // Limit due to O(n^2) memory
};

/**
 * @brief CUDA-based outlier remover
 * 
 * Implements GPU-accelerated outlier detection using:
 * - IQR (Interquartile Range) method
 * - Z-score method
 * - LOF (Local Outlier Factor) method
 */
class CudaOutlierRemover {
public:
    CudaOutlierRemover(const CudaOutlierRemoverConfig& config = {});
    ~CudaOutlierRemover();
    
    /**
     * @brief Remove outliers from points and normals
     */
    GpuOutlierRemovalResult remove(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Remove outliers from points only
     */
    GpuOutlierRemovalResult remove_points(const Eigen::MatrixXd& points);
    
    /**
     * @brief Check if CUDA is available
     */
    static bool is_available();
    
    /**
     * @brief Get last error message
     */
    const std::string& get_last_error() const { return last_error_; }

private:
    CudaOutlierRemoverConfig config_;
    std::string last_error_;
    bool cuda_initialized_ = false;
    
    /**
     * @brief Initialize CUDA context
     */
    bool init_cuda();
    
    /**
     * @brief Remove outliers using IQR method
     */
    GpuOutlierRemovalResult remove_iqr(
        const double* d_points,
        int n_points,
        int n_dimensions
    );
    
    /**
     * @brief Remove outliers using Z-score method
     */
    GpuOutlierRemovalResult remove_zscore(
        const double* d_points,
        int n_points,
        int n_dimensions
    );
    
    /**
     * @brief Remove outliers using LOF method
     */
    GpuOutlierRemovalResult remove_lof(
        const double* d_points,
        int n_points,
        int n_dimensions
    );
    
    /**
     * @brief Compact valid points
     */
    void compact_points(
        const double* d_points,
        const int* d_is_outlier,
        int n_points,
        int n_dimensions,
        double* d_compacted,
        int* d_valid_indices,
        int* n_valid
    );
};

// ============================================================================
// Implementation
// ============================================================================

inline bool CudaOutlierRemover::is_available() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    return (err == cudaSuccess && device_count > 0);
}

} // namespace cuda_preprocessing

#endif // CUDA_OUTLIER_REMOVER_CUH
