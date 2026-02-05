#pragma once

#include <Eigen/Dense>
#include <string>
#include <vector>
#include <optional>
#include <cuda_runtime.h>

#include "cuda_outlier_kernels.cuh"

namespace cuda_preprocessing {

/**
 * @brief Конфигурация CUDA предобработки
 */
struct CudaPreprocessorConfig {
    bool use_gpu = true;
    int device_id = 0;
    double iqr_multiplier = 1.5;
    double zscore_threshold = 3.0;
    bool validate_nan_inf = true;
    bool compute_bounding_box = true;
    bool remove_outliers = true;
};

/**
 * @brief Результат CUDA предобработки
 */
struct CudaPreprocessingResult {
    Eigen::MatrixXd points;
    Eigen::MatrixXd normals;
    std::vector<int> valid_indices;
    std::vector<int> removed_indices;
    
    size_t input_count = 0;
    size_t output_count = 0;
    size_t nan_inf_count = 0;
    size_t outlier_count = 0;
    
    double preprocessing_time_ms = 0.0;
    bool success = true;
    std::string error_message;
};

/**
 * @brief CUDA-ускоренный предобработчик данных
 * 
 * Использует GPU для быстрой валидации и удаления выбросов.
 */
class CudaPreprocessor {
public:
    explicit CudaPreprocessor(const CudaPreprocessorConfig& config = {});
    
    /**
     * @brief Выполнить предобработку данных на GPU
     */
    CudaPreprocessingResult process(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Только удалить выбросы (без валидации NaN/Inf)
     */
    CudaPreprocessingResult remove_outliers_only(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Проверить доступность GPU
     */
    static bool is_gpu_available();
    
    /**
     * @brief Получить имя GPU устройства
     */
    static std::string get_device_name();
    
    const CudaPreprocessorConfig& get_config() const { return config_; }

private:
    CudaPreprocessorConfig config_;
    
    /**
     * @brief Инициализировать GPU
     */
    bool init_gpu();
    
    /**
     * @brief Освободить ресурсы GPU
     */
    void cleanup();
    
    // GPU ресурсы
    cudaStream_t stream_ = nullptr;
    bool gpu_initialized_ = false;
};

} // namespace cuda_preprocessing
