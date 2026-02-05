/**
 * @file cuda_validator.cuh
 * @brief CUDA-based data validator for GPU-accelerated preprocessing
 * @author Generated for Step 1.1 CUDA
 * @date 2026-02-05
 */

#ifndef CUDA_VALIDATOR_CUH
#define CUDA_VALIDATOR_CUH

#include "cuda_outlier_kernels.cuh"
#include <Eigen/Dense>
#include <vector>
#include <string>
#include <memory>

namespace cuda_preprocessing {

/**
 * @brief Result of CUDA validation
 */
struct CudaValidationResult {
    bool is_valid = true;
    size_t nan_inf_count = 0;
    size_t out_of_bounds_count = 0;
    double validation_time_ms = 0.0;
    std::vector<int> invalid_indices;
    std::vector<std::string> error_messages;
    std::string last_error;  // For single error messages
    
    // Bounding box computed on GPU
    Eigen::VectorXd computed_min_bound;
    Eigen::VectorXd computed_max_bound;
};

/**
 * @brief Configuration for CUDA validation
 */
struct CudaValidatorConfig {
    bool check_nan_inf = true;
    bool check_bounding_box = true;
    Eigen::VectorXd bounding_box_min;  // If empty, computed from data
    Eigen::VectorXd bounding_box_max;  // If empty, computed from data
    double nan_tolerance = 1e-10;
    int threads_per_block = 256;
    int cuda_device_id = 0;  // GPU device to use
};

/**
 * @brief CUDA-based data validator
 * 
 * Provides GPU-accelerated validation for:
 * - NaN/Inf detection
 * - Bounding box verification
 */
class CudaValidator {
public:
    CudaValidator(const CudaValidatorConfig& config = {});
    ~CudaValidator();
    
    /**
     * @brief Validate points on GPU
     */
    CudaValidationResult validate(const Eigen::MatrixXd& points);
    
    /**
     * @brief Check if CUDA is available
     */
    static bool is_available();
    
    /**
     * @brief Get last CUDA error message
     */
    const std::string& get_last_error() const { return last_error_; }

private:
    CudaValidatorConfig config_;
    std::string last_error_;
    bool cuda_initialized_ = false;
    
    /**
     * @brief Initialize CUDA context
     */
    bool init_cuda();
    
    /**
     * @brief Validate NaN/Inf on GPU
     */
    CudaValidationResult validate_nan_inf(
        const double* d_points,
        int n_points,
        int n_dimensions
    );
    
    /**
     * @brief Compute bounding box on GPU
     */
    void compute_bounding_box_gpu(
        const double* d_points,
        int n_points,
        int n_dimensions,
        double* d_min,
        double* d_max
    );
    
    /**
     * @brief Validate bounding box on GPU
     */
    CudaValidationResult validate_bounding_box_gpu(
        const double* d_points,
        int n_points,
        int n_dimensions,
        const double* h_min_bound,
        const double* h_max_bound
    );
};

// ============================================================================
// Implementation
// ============================================================================

inline bool CudaValidator::is_available() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    return (err == cudaSuccess && device_count > 0);
}

} // namespace cuda_preprocessing

#endif // CUDA_VALIDATOR_CUH
