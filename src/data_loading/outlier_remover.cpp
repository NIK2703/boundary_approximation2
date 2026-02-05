/**
 * @file outlier_remover.cpp
 * @brief Implementation of outlier removal methods
 * @author Generated for Step 1.1.2
 * @date 2026-02-05
 */

#include "outlier_remover.hpp"
#include "../utils/logger.hpp"
#include "../utils/timer.hpp"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include <iostream>
#include <omp.h>

namespace data_loading {

// Helper for logging
static Logger& logger = Logger::instance();

// ============================================================================
// Constructor
// ============================================================================

OutlierRemover::OutlierRemover(const OutlierRemoverConfig& config)
    : config_(config) {}

// ============================================================================
// Public Interface
// ============================================================================

OutlierRemovalResult OutlierRemover::remove(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    OutlierRemovalResult result;
    Timer timer;
    timer.reset();
    
    // Validate input
    if (points.rows() == 0) {
        logger.warn("OutlierRemover::remove - Empty points matrix");
        result.filtered_points = points;
        result.filtered_normals = normals;
        result.valid_indices.clear();
        result.removed_count = 0;
        result.threshold_used = 0.0;
        result.preprocessing_time_ms = timer.elapsed_ms();
        return result;
    }
    
    // Check if outlier removal is enabled
    if (!config_.enable_outlier_removal) {
        logger.debug("OutlierRemover - Outlier removal disabled");
        result.filtered_points = points;
        result.filtered_normals = normals;
        for (int i = 0; i < points.rows(); ++i) {
            result.valid_indices.push_back(i);
        }
        result.removed_count = 0;
        result.threshold_used = 0.0;
        result.preprocessing_time_ms = timer.elapsed_ms();
        return result;
    }
    
    // Route to appropriate method
    switch (config_.method) {
        case OutlierMethod::IQR:
            result = remove_iqr(points, normals);
            break;
        case OutlierMethod::Z_SCORE:
            result = remove_z_score(points, normals);
            break;
        case OutlierMethod::LOF:
            result = remove_lof(points, normals);
            break;
        default:
            logger.error("Unknown outlier removal method");
            result = remove_iqr(points, normals);  // Default to IQR
            break;
    }
    
    result.preprocessing_time_ms = timer.elapsed_ms();
    logger.info("Outlier removal completed: " + std::to_string(result.removed_count) + 
             " points removed (" + std::to_string(result.preprocessing_time_ms) + " ms)");
    
    return result;
}

OutlierRemovalResult OutlierRemover::remove_points(const Eigen::MatrixXd& points) {
    // Create empty normals matrix if not provided
    Eigen::MatrixXd empty_normals;
    return remove(points, empty_normals);
}

std::vector<std::string> OutlierRemover::get_method_names() {
    return {"IQR", "Z-SCORE", "LOF"};
}

// ============================================================================
// IQR Method Implementation
// ============================================================================

OutlierRemovalResult OutlierRemover::remove_iqr(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    OutlierRemovalResult result;
    const size_t n = static_cast<size_t>(points.rows());
    
    // Step 1: Compute centroid
    Eigen::VectorXd centroid = compute_centroid(points);
    
    // Step 2: Compute distances to centroid
    std::vector<double> distances = compute_distances_to_centroid(points, centroid);
    
    // Step 3: Sort distances and get sorted indices
    std::vector<size_t> sorted_indices(n);
    std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
    std::sort(sorted_indices.begin(), sorted_indices.end(),
        [&distances](size_t a, size_t b) { return distances[a] < distances[b]; });
    
    // Step 4: Compute quartiles
    size_t q1_idx = static_cast<size_t>(0.25 * n);
    size_t q3_idx = static_cast<size_t>(0.75 * n);
    double q1 = distances[sorted_indices[q1_idx]];
    double q3 = distances[sorted_indices[q3_idx]];
    double iqr = q3 - q1;
    
    // Step 5: Determine bounds
    double lower_bound = q1 - config_.iqr_multiplier * iqr;
    double upper_bound = q3 + config_.iqr_multiplier * iqr;
    
    // Step 6: Filter points
    result.valid_indices.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (distances[i] >= lower_bound && distances[i] <= upper_bound) {
            result.valid_indices.push_back(static_cast<int>(i));
        }
    }
    
    // Step 7: Filter data
    filter_data(points, normals, result.valid_indices, result);
    
    result.threshold_used = upper_bound;
    result.statistics.q1_distance = q1;
    result.statistics.q3_distance = q3;
    result.statistics.iqr = iqr;
    
    compute_statistics(distances, result);
    
    logger.debug("IQR method: bounds=[" + std::to_string(lower_bound) + ", " + 
              std::to_string(upper_bound) + "], removed=" + 
              std::to_string(result.removed_count));
    
    return result;
}

// ============================================================================
// Z-score Method Implementation
// ============================================================================

OutlierRemovalResult OutlierRemover::remove_z_score(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    OutlierRemovalResult result;
    const size_t n = static_cast<size_t>(points.rows());
    
    // Step 1: Compute centroid
    Eigen::VectorXd centroid = compute_centroid(points);
    
    // Step 2: Compute distances to centroid
    std::vector<double> distances = compute_distances_to_centroid(points, centroid);
    
    // Step 3: Compute mean
    double sum = std::accumulate(distances.begin(), distances.end(), 0.0);
    double mean = sum / n;
    
    // Step 4: Compute standard deviation
    double sq_sum = 0.0;
    #pragma omp parallel for reduction(+:sq_sum) if(config_.enable_parallel && n > config_.parallel_threshold)
    for (size_t i = 0; i < n; ++i) {
        sq_sum += (distances[i] - mean) * (distances[i] - mean);
    }
    double variance = sq_sum / n;
    double stddev = std::sqrt(variance);
    
    // Handle case where stddev is 0 (all points at same distance)
    if (stddev < std::numeric_limits<double>::epsilon()) {
        logger.warn("Z-score method: zero standard deviation, all points kept");
        result.valid_indices.reserve(n);
        for (int i = 0; i < points.rows(); ++i) {
            result.valid_indices.push_back(i);
        }
        filter_data(points, normals, result.valid_indices, result);
        result.threshold_used = 0.0;
        compute_statistics(distances, result);
        return result;
    }
    
    // Step 5: Compute Z-scores and filter
    result.valid_indices.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        double z_score = std::abs(distances[i] - mean) / stddev;
        if (z_score <= config_.z_threshold) {
            result.valid_indices.push_back(static_cast<int>(i));
        }
    }
    
    // Step 6: Filter data
    filter_data(points, normals, result.valid_indices, result);
    
    result.threshold_used = config_.z_threshold;
    compute_statistics(distances, result);
    
    logger.debug("Z-score method: mean=" + std::to_string(mean) + 
              ", stddev=" + std::to_string(stddev) + 
              ", threshold=" + std::to_string(config_.z_threshold) +
              ", removed=" + std::to_string(result.removed_count));
    
    return result;
}

// ============================================================================
// LOF Method Implementation
// ============================================================================

OutlierRemovalResult OutlierRemover::remove_lof(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    OutlierRemovalResult result;
    const size_t n = static_cast<size_t>(points.rows());
    
    // Step 1: Compute k-nearest neighbors
    int k = std::min(config_.lof_k, static_cast<int>(n) - 1);
    if (k < 1) {
        logger.warn("LOF method: too few points, using Z-score instead");
        return remove_z_score(points, normals);
    }
    
    logger.debug("LOF method: computing " + std::to_string(k) + "-nearest neighbors");
    std::vector<std::vector<int>> neighbors = compute_k_neighbors(points, k);
    
    // Step 2: Compute LOF scores
    std::vector<double> lof_scores = compute_lof_scores(points, neighbors);
    
    // Step 3: Filter points with LOF threshold
    result.valid_indices.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (lof_scores[i] <= config_.lof_threshold) {
            result.valid_indices.push_back(static_cast<int>(i));
        }
    }
    
    // Step 4: Filter data
    filter_data(points, normals, result.valid_indices, result);
    
    result.threshold_used = config_.lof_threshold;
    
    // Compute distance statistics for reporting
    Eigen::VectorXd centroid = compute_centroid(points);
    std::vector<double> distances = compute_distances_to_centroid(points, centroid);
    compute_statistics(distances, result);
    
    logger.debug("LOF method: threshold=" + std::to_string(config_.lof_threshold) +
              ", removed=" + std::to_string(result.removed_count));
    
    return result;
}

// ============================================================================
// Helper Methods
// ============================================================================

Eigen::VectorXd OutlierRemover::compute_centroid(const Eigen::MatrixXd& points) const {
    return points.colwise().mean();
}

std::vector<double> OutlierRemover::compute_distances_to_centroid(
    const Eigen::MatrixXd& points,
    const Eigen::VectorXd& centroid
) const {
    const size_t n = static_cast<size_t>(points.rows());
    const int dims = points.cols();
    std::vector<double> distances(n);
    
    #pragma omp parallel for if(config_.enable_parallel && n > config_.parallel_threshold)
    for (size_t i = 0; i < n; ++i) {
        double dist_sq = 0.0;
        for (int j = 0; j < dims; ++j) {
            double diff = points(i, j) - centroid(j);
            dist_sq += diff * diff;
        }
        distances[i] = std::sqrt(dist_sq);
    }
    
    return distances;
}

std::vector<std::vector<int>> OutlierRemover::compute_k_neighbors(
    const Eigen::MatrixXd& points,
    int k
) const {
    const size_t n = static_cast<size_t>(points.rows());
    const int dims = points.cols();
    std::vector<std::vector<int>> neighbors(n);
    
    // For each point, find k nearest neighbors
    #pragma omp parallel for if(config_.enable_parallel && n > config_.parallel_threshold)
    for (size_t i = 0; i < n; ++i) {
        // Compute distances to all other points
        std::vector<std::pair<double, int>> dists;
        dists.reserve(n - 1);
        
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            
            double dist_sq = 0.0;
            for (int d = 0; d < dims; ++d) {
                double diff = points(i, d) - points(j, d);
                dist_sq += diff * diff;
            }
            dists.push_back({std::sqrt(dist_sq), static_cast<int>(j)});
        }
        
        // Sort by distance
        std::partial_sort(dists.begin(), dists.begin() + k, dists.end(),
            [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                return a.first < b.first;
            });
        
        // Take k nearest
        neighbors[i].reserve(k);
        for (int j = 0; j < k && j < static_cast<int>(dists.size()); ++j) {
            neighbors[i].push_back(dists[j].second);
        }
    }
    
    return neighbors;
}

std::vector<double> OutlierRemover::compute_lof_scores(
    const Eigen::MatrixXd& points,
    const std::vector<std::vector<int>>& neighbors
) const {
    const size_t n = static_cast<size_t>(points.rows());
    const int dims = points.cols();
    
    // Compute reachability distance for each point
    std::vector<std::vector<double>> reach_dist(n);
    for (size_t i = 0; i < n; ++i) {
        reach_dist[i].reserve(neighbors[i].size());
        for (int neighbor_idx : neighbors[i]) {
            // Find k-distance of neighbor
            double neighbor_k_dist = 0.0;
            for (int nb : neighbors[neighbor_idx]) {
                double dist_sq = 0.0;
                for (int d = 0; d < dims; ++d) {
                    double diff = points(neighbor_idx, d) - points(nb, d);
                    dist_sq += diff * diff;
                }
                neighbor_k_dist = std::max(neighbor_k_dist, std::sqrt(dist_sq));
            }
            
            // Compute distance to this neighbor
            double dist = 0.0;
            for (int d = 0; d < dims; ++d) {
                double diff = points(i, d) - points(neighbor_idx, d);
                dist += diff * diff;
            }
            dist = std::sqrt(dist);
            
            // Reachability distance
            reach_dist[i].push_back(std::max(neighbor_k_dist, dist));
        }
    }
    
    // Compute local reachability density
    std::vector<double> lrd(n);
    for (size_t i = 0; i < n; ++i) {
        if (neighbors[i].empty()) {
            lrd[i] = std::numeric_limits<double>::infinity();
            continue;
        }
        
        double sum = 0.0;
        for (double rd : reach_dist[i]) {
            sum += rd;
        }
        lrd[i] = neighbors[i].size() / sum;
    }
    
    // Compute LOF scores
    std::vector<double> lof_scores(n);
    for (size_t i = 0; i < n; ++i) {
        if (neighbors[i].empty()) {
            lof_scores[i] = 1.0;
            continue;
        }
        
        double sum = 0.0;
        for (int neighbor_idx : neighbors[i]) {
            sum += lrd[neighbor_idx];
        }
        lof_scores[i] = lrd[i] > 0 ? (sum / neighbors[i].size()) / lrd[i] : 1.0;
    }
    
    return lof_scores;
}

void OutlierRemover::filter_data(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals,
    const std::vector<int>& valid_indices,
    OutlierRemovalResult& result
) const {
    const size_t m = valid_indices.size();
    const int n_dims = points.cols();
    
    result.filtered_points.resize(m, n_dims);
    if (!normals.isZero() && normals.rows() > 0) {
        result.filtered_normals.resize(m, n_dims);
    }
    
    for (size_t i = 0; i < m; ++i) {
        result.filtered_points.row(i) = points.row(valid_indices[i]);
        if (result.filtered_normals.rows() > 0) {
            result.filtered_normals.row(i) = normals.row(valid_indices[i]);
        }
    }
    
    result.removed_count = points.rows() - m;
}

void OutlierRemover::compute_statistics(
    const std::vector<double>& distances,
    OutlierRemovalResult& result
) const {
    if (distances.empty()) {
        result.statistics = {};
        return;
    }
    
    double sum = std::accumulate(distances.begin(), distances.end(), 0.0);
    result.statistics.mean_distance = sum / distances.size();
    
    double sq_sum = 0.0;
    for (double d : distances) {
        sq_sum += (d - result.statistics.mean_distance) * (d - result.statistics.mean_distance);
    }
    result.statistics.stddev_distance = std::sqrt(sq_sum / distances.size());
    
    result.statistics.min_distance = *std::min_element(distances.begin(), distances.end());
    result.statistics.max_distance = *std::max_element(distances.begin(), distances.end());
}

} // namespace data_loading
