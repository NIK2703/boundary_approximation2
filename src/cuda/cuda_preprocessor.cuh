/**
 * @file cuda_preprocessor.cuh
 * @brief Unified CUDA data preprocessing (Step 1.1)
 * @author Generated for Step 1.1 CUDA
 * @date 2026-02-05
 */

#ifndef CUDA_PREPROCESSOR_CUH
#define CUDA_PREPROCESSOR_CUH

#include "cuda_validator.cuh"
#include "cuda_outlier_remover.cuh"
#include <Eigen/Dense>
#include <string>
#include <memory>

namespace cuda_preprocessing {

/**
 * @brief Combined preprocessing result
 */
struct CudaPreprocessingResult {
    Eigen::MatrixXd points;
    Eigen::MatrixXd normals;
    std::vector<int> valid_indices;
    std::vector<int> removed_indices;
    
    // Validation info
    CudaValidationResult validation;
    
    // Outlier removal info
    GpuOutlierRemovalResult outlier_removal;
    
    // Combined statistics
    struct Statistics {
        size_t input_count = 0;
        size_t output_count = 0;
        size_t invalid_count = 0;
        size_t outlier_count = 0;
        double total_time_ms = 0.0;
        bool gpu_used = true;
    } statistics;
    
    bool success = true;
    std::string error_message;
};

/**
 * @brief Combined configuration for CUDA preprocessing
 */
struct CudaPreprocessorConfig {
    // GPU settings
    bool use_gpu_if_available = true;
    size_t gpu_threshold_points = 10000;  // Use GPU if > this many points
    int cuda_device_id = 0;
    
    // Validation settings
    bool enable_validation = true;
    CudaValidatorConfig validator_config;
    
    // Outlier removal settings
    bool enable_outlier_removal = true;
    CudaOutlierRemoverConfig outlier_config;
};

/**
 * @brief Unified CUDA data preprocessor
 * 
 * Combines validation and outlier removal for GPU-accelerated preprocessing.
 * Automatically falls back to CPU if GPU is not available or data is too small.
 */
class CudaPreprocessor {
public:
    explicit CudaPreprocessor(const CudaPreprocessorConfig& config = {});
    ~CudaPreprocessor();
    
    /**
     * @brief Process points and normals using GPU
     */
    CudaPreprocessingResult process(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Process points only using GPU
     */
    CudaPreprocessingResult process_points(const Eigen::MatrixXd& points);
    
    /**
     * @brief Check if GPU processing is available and recommended
     */
    bool is_gpu_available() const { return gpu_available_; }
    
    /**
     * @brief Get configuration
     */
    const CudaPreprocessorConfig& get_config() const { return config_; }
    
    /**
     * @brief Get last error message
     */
    const std::string& get_last_error() const { return last_error_; }

private:
    CudaPreprocessorConfig config_;
    std::string last_error_;
    bool gpu_available_ = false;
    std::unique_ptr<CudaValidator> validator_;
    std::unique_ptr<CudaOutlierRemover> outlier_remover_;
    
    /**
     * @brief Initialize GPU resources
     */
    bool init_gpu();
    
    /**
     * @brief Fallback to CPU processing
     */
    CudaPreprocessingResult fallback_cpu(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
};

// ============================================================================
// Implementation
// ============================================================================

} // namespace cuda_preprocessing

#endif // CUDA_PREPROCESSOR_CUH
