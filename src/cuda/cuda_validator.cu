/**
 * @file cuda_validator.cu
 * @brief CUDA validator implementation
 * @author Generated for Step 1.1 CUDA
 * @date 2026-02-05
 */

#include "cuda_validator.cuh"
#include <iostream>
#include <chrono>

namespace cuda_preprocessing {

// ============================================================================
// CudaValidator Implementation
// ============================================================================

CudaValidator::CudaValidator(const CudaValidatorConfig& config)
    : config_(config) {}

CudaValidator::~CudaValidator() {
    // CUDA context cleanup is automatic
}

bool CudaValidator::init_cuda() {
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
    
    // Set device
    err = cudaSetDevice(std::min(config_.cuda_device_id, device_count - 1));
    if (err != cudaSuccess) {
        last_error_ = "Failed to set CUDA device: " + std::string(cudaGetErrorString(err));
        return false;
    }
    
    cuda_initialized_ = true;
    return true;
}

CudaValidationResult CudaValidator::validate_nan_inf(
    const double* d_points,
    int n_points,
    int n_dimensions
) {
    CudaValidationResult result;
    auto start = std::chrono::high_resolution_clock::now();
    
    // Allocate device memory
    int* d_error_count;
    int* d_has_error;
    cudaMalloc(&d_error_count, sizeof(int));
    cudaMalloc(&d_has_error, n_points * sizeof(int));
    
    cudaMemset(d_error_count, 0, sizeof(int));
    
    // Launch kernel
    int threads = config_.threads_per_block;
    int blocks = (n_points + threads - 1) / threads;
    
    validate_nan_inf_kernel<<<blocks, threads>>>(
        d_points, n_points, n_dimensions, d_error_count, d_has_error
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        result.last_error = "Kernel launch failed: " + std::string(cudaGetErrorString(err));
        cudaFree(d_error_count);
        cudaFree(d_has_error);
        return result;
    }
    
    cudaDeviceSynchronize();
    
    // Copy error count
    cudaMemcpy(&result.nan_inf_count, d_error_count, sizeof(int), cudaMemcpyDeviceToHost);
    
    // Get invalid indices
    if (result.nan_inf_count > 0) {
        std::vector<int> h_has_error(n_points);
        cudaMemcpy(h_has_error.data(), d_has_error, n_points * sizeof(int), cudaMemcpyDeviceToHost);
        
        for (int i = 0; i < n_points; ++i) {
            if (h_has_error[i]) {
                result.invalid_indices.push_back(i);
            }
        }
    }
    
    result.is_valid = (result.nan_inf_count == 0);
    
    if (!result.is_valid) {
        result.error_messages.push_back(
            "Found " + std::to_string(result.nan_inf_count) + " NaN/Inf values"
        );
    }
    
    cudaFree(d_error_count);
    cudaFree(d_has_error);
    
    auto end = std::chrono::high_resolution_clock::now();
    result.validation_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    return result;
}

void CudaValidator::compute_bounding_box_gpu(
    const double* d_points,
    int n_points,
    int n_dimensions,
    double* d_min,
    double* d_max
) {
    int threads = config_.threads_per_block;
    
    compute_bounding_box_kernel<<<n_dimensions, threads>>>(
        d_points, n_points, n_dimensions, d_min, d_max
    );
    
    cudaDeviceSynchronize();
}

CudaValidationResult CudaValidator::validate_bounding_box_gpu(
    const double* d_points,
    int n_points,
    int n_dimensions,
    const double* h_min_bound,
    const double* h_max_bound
) {
    CudaValidationResult result;
    auto start = std::chrono::high_resolution_clock::now();
    
    // Allocate device memory for bounds
    double* d_min_bound;
    double* d_max_bound;
    int* d_is_valid;
    
    cudaMalloc(&d_min_bound, n_dimensions * sizeof(double));
    cudaMalloc(&d_max_bound, n_dimensions * sizeof(double));
    cudaMalloc(&d_is_valid, n_points * sizeof(int));
    
    cudaMemcpy(d_min_bound, h_min_bound, n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_max_bound, h_max_bound, n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    
    // Launch validation kernel
    int threads = config_.threads_per_block;
    int blocks = (n_points + threads - 1) / threads;
    
    validate_bounding_box_kernel<<<blocks, threads>>>(
        d_points, n_points, n_dimensions, d_min_bound, d_max_bound, d_is_valid
    );
    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        result.last_error = "Kernel launch failed: " + std::string(cudaGetErrorString(err));
        cudaFree(d_min_bound);
        cudaFree(d_max_bound);
        cudaFree(d_is_valid);
        return result;
    }
    
    cudaDeviceSynchronize();
    
    // Copy results
    std::vector<int> h_is_valid(n_points);
    cudaMemcpy(h_is_valid.data(), d_is_valid, n_points * sizeof(int), cudaMemcpyDeviceToHost);
    
    // Count invalid
    for (int i = 0; i < n_points; ++i) {
        if (h_is_valid[i] == 0) {
            result.invalid_indices.push_back(i);
            result.out_of_bounds_count++;
        }
    }
    
    result.is_valid = (result.out_of_bounds_count == 0);
    
    if (!result.is_valid) {
        result.error_messages.push_back(
            "Found " + std::to_string(result.out_of_bounds_count) + " points out of bounding box"
        );
    }
    
    cudaFree(d_min_bound);
    cudaFree(d_max_bound);
    cudaFree(d_is_valid);
    
    auto end = std::chrono::high_resolution_clock::now();
    result.validation_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    return result;
}

CudaValidationResult CudaValidator::validate(const Eigen::MatrixXd& points) {
    CudaValidationResult result;
    
    if (!init_cuda()) {
        result.last_error = last_error_;
        result.is_valid = false;
        return result;
    }
    
    int n_points = static_cast<int>(points.rows());
    int n_dimensions = static_cast<int>(points.cols());
    
    // Allocate device memory
    double* d_points;
    cudaMalloc(&d_points, n_points * n_dimensions * sizeof(double));
    cudaMemcpy(d_points, points.data(), n_points * n_dimensions * sizeof(double), cudaMemcpyHostToDevice);
    
    // Validate NaN/Inf
    if (config_.check_nan_inf) {
        auto nan_result = validate_nan_inf(d_points, n_points, n_dimensions);
        result.nan_inf_count = nan_result.nan_inf_count;
        result.invalid_indices.insert(result.invalid_indices.end(),
                                      nan_result.invalid_indices.begin(),
                                      nan_result.invalid_indices.end());
        result.error_messages.insert(result.error_messages.end(),
                                     nan_result.error_messages.begin(),
                                     nan_result.error_messages.end());
        result.validation_time_ms += nan_result.validation_time_ms;
    }
    
    // Validate bounding box
    if (config_.check_bounding_box && result.nan_inf_count == 0) {
        Eigen::VectorXd min_bound, max_bound;
        
        if (config_.bounding_box_min.size() == 0) {
            // Compute bounding box on GPU
            double* d_min;
            double* d_max;
            cudaMalloc(&d_min, n_dimensions * sizeof(double));
            cudaMalloc(&d_max, n_dimensions * sizeof(double));
            
            compute_bounding_box_gpu(d_points, n_points, n_dimensions, d_min, d_max);
            
            min_bound.resize(n_dimensions);
            max_bound.resize(n_dimensions);
            cudaMemcpy(min_bound.data(), d_min, n_dimensions * sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(max_bound.data(), d_max, n_dimensions * sizeof(double), cudaMemcpyDeviceToHost);
            
            cudaFree(d_min);
            cudaFree(d_max);
            
            result.computed_min_bound = min_bound;
            result.computed_max_bound = max_bound;
        } else {
            min_bound = config_.bounding_box_min;
            max_bound = config_.bounding_box_max;
        }
        
        auto bb_result = validate_bounding_box_gpu(
            d_points, n_points, n_dimensions, min_bound.data(), max_bound.data()
        );
        result.out_of_bounds_count = bb_result.out_of_bounds_count;
        result.invalid_indices.insert(result.invalid_indices.end(),
                                     bb_result.invalid_indices.begin(),
                                     bb_result.invalid_indices.end());
        result.error_messages.insert(result.error_messages.end(),
                                     bb_result.error_messages.begin(),
                                     bb_result.error_messages.end());
        result.validation_time_ms += bb_result.validation_time_ms;
    }
    
    result.is_valid = (result.nan_inf_count == 0 && result.out_of_bounds_count == 0);
    
    cudaFree(d_points);
    
    return result;
}

} // namespace cuda_preprocessing
