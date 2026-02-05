#include "cuda_preprocessor.hpp"
#include "../utils/logger.hpp"
#include "../utils/timer.hpp"
#include <algorithm>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/copy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

namespace cuda_preprocessing {

CudaPreprocessor::CudaPreprocessor(const CudaPreprocessorConfig& config)
    : config_(config) {
    if (config_.use_gpu) {
        gpu_initialized_ = init_gpu();
        if (!gpu_initialized_) {
            auto& logger = Logger::instance();
            logger.warn("CudaPreprocessor: GPU initialization failed, falling back to CPU");
            config_.use_gpu = false;
        }
    }
}

bool CudaPreprocessor::init_gpu() {
    cudaError_t err = cudaSetDevice(config_.device_id);
    if (err != cudaSuccess) {
        return false;
    }
    
    err = cudaStreamCreate(&stream_);
    if (err != cudaSuccess) {
        return false;
    }
    
    return true;
}

void CudaPreprocessor::cleanup() {
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

bool CudaPreprocessor::is_gpu_available() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    return (err == cudaSuccess && device_count > 0);
}

std::string CudaPreprocessor::get_device_name() {
    int device_id = 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return "Unknown";
    }
    return std::string(prop.name);
}

CudaPreprocessingResult CudaPreprocessor::process(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    CudaPreprocessingResult result;
    Timer timer;
    timer.reset();
    
    auto& logger = Logger::instance();
    
    if (!config_.use_gpu || !gpu_initialized_) {
        result.success = false;
        result.error_message = "GPU not available";
        return result;
    }
    
    result.input_count = points.rows();
    int n_points = static_cast<int>(points.rows());
    int n_dimensions = points.cols();
    
    if (n_points == 0) {
        result.success = false;
        result.error_message = "No points to process";
        return result;
    }
    
    // Allocate GPU memory
    double* d_points;
    double* d_normals = nullptr;
    int* d_is_valid;
    
    CUDA_CHECK(cudaMalloc(&d_points, n_points * n_dimensions * sizeof(double)));
    if (normals.rows() > 0) {
        CUDA_CHECK(cudaMalloc(&d_normals, n_points * n_dimensions * sizeof(double)));
    }
    CUDA_CHECK(cudaMalloc(&d_is_valid, n_points * sizeof(int)));
    
    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_points, points.data(), 
                          n_points * n_dimensions * sizeof(double), 
                          cudaMemcpyHostToDevice));
    if (d_normals) {
        CUDA_CHECK(cudaMemcpy(d_normals, normals.data(),
                              n_points * n_dimensions * sizeof(double),
                              cudaMemcpyHostToDevice));
    }
    
    // Initialize validity array to 1 (valid)
    std::vector<int> h_is_valid(n_points, 1);
    CUDA_CHECK(cudaMemcpy(d_is_valid, h_is_valid.data(),
                          n_points * sizeof(int), cudaMemcpyHostToDevice));
    
    // Step 1: Validate NaN/Inf
    if (config_.validate_nan_inf) {
        int* d_error_count;
        int* d_has_error;
        CUDA_CHECK(cudaMalloc(&d_error_count, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_has_error, n_points * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_error_count, 0, sizeof(int)));
        
        int threads = get_threads_per_block(n_points);
        int blocks = get_num_blocks(n_points, threads);
        
        validate_nan_inf_kernel<<<blocks, threads, 0, stream_>>>(
            d_points, n_points, n_dimensions, d_error_count, d_has_error
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        int error_count = 0;
        CUDA_CHECK(cudaMemcpy(&error_count, d_error_count, sizeof(int), cudaMemcpyDeviceToHost));
        result.nan_inf_count = error_count;
        
        // Mark invalid points
        std::vector<int> h_has_error(n_points);
        CUDA_CHECK(cudaMemcpy(h_has_error.data(), d_has_error, 
                              n_points * sizeof(int), cudaMemcpyDeviceToHost));
        
        for (int i = 0; i < n_points; ++i) {
            if (h_has_error[i]) {
                h_is_valid[i] = 0;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_is_valid, h_is_valid.data(),
                              n_points * sizeof(int), cudaMemcpyHostToDevice));
        
        CUDA_CHECK(cudaFree(d_error_count));
        CUDA_CHECK(cudaFree(d_has_error));
        
        if (config_.use_gpu && logger.should_log(Logger::Level::DEBUG)) {
            logger.debug("CudaPreprocessor: found " + std::to_string(error_count) + 
                        " points with NaN/Inf");
        }
    }
    
    // Step 2: Remove outliers using IQR method
    if (config_.remove_outliers && result.nan_inf_count < static_cast<size_t>(n_points)) {
        // Compute distances to centroid
        Eigen::VectorXd centroid = points.colwise().mean();
        double* d_centroid;
        double* d_distances;
        
        CUDA_CHECK(cudaMalloc(&d_centroid, n_dimensions * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_distances, n_points * sizeof(double)));
        
        CUDA_CHECK(cudaMemcpy(d_centroid, centroid.data(),
                              n_dimensions * sizeof(double), cudaMemcpyHostToDevice));
        
        int threads = get_threads_per_block(n_points);
        int blocks = get_num_blocks(n_points, threads);
        
        compute_distances_to_centroid_kernel<<<blocks, threads, 0, stream_>>>(
            d_points, n_points, n_dimensions, d_centroid, d_distances
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Compute statistics (on CPU for simplicity)
        std::vector<double> h_distances(n_points);
        CUDA_CHECK(cudaMemcpy(h_distances.data(), d_distances,
                              n_points * sizeof(double), cudaMemcpyDeviceToHost));
        
        double mean, stddev, min_val, max_val, q1, q3, iqr;
        compute_statistics(d_distances, n_points, mean, stddev, 
                          min_val, max_val, q1, q3, iqr);
        
        // Identify outliers
        int* d_outlier_flags;
        CUDA_CHECK(cudaMalloc(&d_outlier_flags, n_points * sizeof(int)));
        
        identify_outliers_iqr_kernel<<<blocks, threads, 0, stream_>>>(
            d_distances, n_points, q1, q3, config_.iqr_multiplier, d_outlier_flags
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        std::vector<int> h_outlier_flags(n_points);
        CUDA_CHECK(cudaMemcpy(h_outlier_flags.data(), d_outlier_flags,
                              n_points * sizeof(int), cudaMemcpyDeviceToHost));
        
        // Combine validity
        size_t outlier_count = 0;
        for (int i = 0; i < n_points; ++i) {
            if (h_is_valid[i] && h_outlier_flags[i]) {
                h_is_valid[i] = 0;
                outlier_count++;
            }
        }
        result.outlier_count = outlier_count;
        
        CUDA_CHECK(cudaFree(d_centroid));
        CUDA_CHECK(cudaFree(d_distances));
        CUDA_CHECK(cudaFree(d_outlier_flags));
        
        if (config_.use_gpu && logger.should_log(Logger::Level::DEBUG)) {
            logger.debug("CudaPreprocessor: identified " + std::to_string(outlier_count) + 
                        " outliers using IQR");
        }
    }
    
    // Step 3: Compact valid points
    // Count valid points
    int valid_count = 0;
    for (int i = 0; i < n_points; ++i) {
        if (h_is_valid[i]) {
            valid_count++;
        }
    }
    result.output_count = valid_count;
    
    if (valid_count > 0) {
        // Create index array for valid points
        std::vector<int> h_valid_indices(valid_count);
        int idx = 0;
        for (int i = 0; i < n_points; ++i) {
            if (h_is_valid[i]) {
                h_valid_indices[idx++] = i;
            }
        }
        
        // Compact points
        result.points.resize(valid_count, n_dimensions);
        int* d_valid_indices;
        CUDA_CHECK(cudaMalloc(&d_valid_indices, valid_count * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_valid_indices, h_valid_indices.data(),
                              valid_count * sizeof(int), cudaMemcpyHostToDevice));
        
        double* d_compacted_points;
        double* d_compacted_normals = nullptr;
        
        CUDA_CHECK(cudaMalloc(&d_compacted_points, valid_count * n_dimensions * sizeof(double)));
        if (d_normals) {
            CUDA_CHECK(cudaMalloc(&d_compacted_normals, valid_count * n_dimensions * sizeof(double)));
        }
        
        int cthreads = get_threads_per_block(valid_count);
        int cblocks = get_num_blocks(valid_count, cthreads);
        
        compact_points_kernel<<<cblocks, cthreads, 0, stream_>>>(
            d_points, d_valid_indices, n_points, valid_count, n_dimensions, d_compacted_points
        );
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Copy back
        CUDA_CHECK(cudaMemcpy(result.points.data(), d_compacted_points,
                              valid_count * n_dimensions * sizeof(double), cudaMemcpyDeviceToHost));
        
        if (d_compacted_normals && normals.rows() > 0) {
            compact_points_kernel<<<cblocks, cthreads, 0, stream_>>>(
                d_normals, d_valid_indices, n_points, valid_count, n_dimensions, d_compacted_normals
            );
            CUDA_CHECK(cudaDeviceSynchronize());
            result.normals.resize(valid_count, n_dimensions);
            CUDA_CHECK(cudaMemcpy(result.normals.data(), d_compacted_normals,
                                  valid_count * n_dimensions * sizeof(double), cudaMemcpyDeviceToHost));
        }
        
        result.valid_indices = h_valid_indices;
        
        // Compute removed indices
        for (int i = 0; i < n_points; ++i) {
            if (!h_is_valid[i]) {
                result.removed_indices.push_back(i);
            }
        }
        
        CUDA_CHECK(cudaFree(d_compacted_points));
        CUDA_CHECK(cudaFree(d_valid_indices));
        if (d_compacted_normals) {
            CUDA_CHECK(cudaFree(d_compacted_normals));
        }
    }
    
    // Cleanup
    CUDA_CHECK(cudaFree(d_points));
    if (d_normals) {
        CUDA_CHECK(cudaFree(d_normals));
    }
    CUDA_CHECK(cudaFree(d_is_valid));
    
    cleanup(); // Free CUDA resources
    
    result.preprocessing_time_ms = timer.elapsed_ms();
    result.success = true;
    
    return result;
}

CudaPreprocessingResult CudaPreprocessor::remove_outliers_only(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    CudaPreprocessorConfig config = config_;
    config.validate_nan_inf = false;
    
    CudaPreprocessor processor(config);
    return processor.process(points, normals);
}

} // namespace cuda_preprocessing
