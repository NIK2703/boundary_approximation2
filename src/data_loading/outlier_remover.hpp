/**
 * @file outlier_remover.hpp
 * @brief Outlier removal for control point preprocessing
 * @author Generated for Step 1.1.2
 * @date 2026-02-05
 */

#ifndef DATA_LOADING_OUTLIER_REMOVER_HPP
#define DATA_LOADING_OUTLIER_REMOVER_HPP

#include <Eigen/Dense>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include <functional>

namespace data_loading {

/**
 * @brief Result of outlier removal operation
 */
struct OutlierRemovalResult {
    Eigen::MatrixXd filtered_points;      ///< Points after outlier removal
    Eigen::MatrixXd filtered_normals;     ///< Normals after outlier removal
    std::vector<int> valid_indices;       ///< Indices of kept points
    size_t removed_count;                 ///< Number of removed points
    double threshold_used;                 ///< Threshold that was applied
    double preprocessing_time_ms;         ///< Time taken for removal

    // Statistics for reporting
    struct Statistics {
        double mean_distance;             ///< Mean distance to centroid
        double stddev_distance;           ///< Standard deviation of distances
        double min_distance;              ///< Minimum distance
        double max_distance;              ///< Maximum distance
        double q1_distance;                ///< First quartile
        double q3_distance;                ///< Third quartile
        double iqr;                        ///< Interquartile range
    } statistics;
};

/**
 * @brief Method used for outlier detection
 */
enum class OutlierMethod {
    IQR,        ///< Interquartile Range method (robust)
    Z_SCORE,    ///< Z-score method (assumes normal distribution)
    LOF         ///< Local Outlier Factor (density-based)
};

/**
 * @brief Configuration for outlier removal
 */
struct OutlierRemoverConfig {
    bool enable_outlier_removal = true;   ///< Enable/disable outlier removal
    OutlierMethod method = OutlierMethod::IQR; ///< Detection method
    
    // IQR parameters
    double iqr_multiplier = 1.5;         ///< IQR multiplier for bounds
    
    // Z-score parameters
    double z_threshold = 3.0;            ///< Z-score threshold
    
    // LOF parameters
    int lof_k = 10;                       ///< Number of neighbors for LOF
    double lof_threshold = 2.0;           ///< LOF score threshold
    
    // Parallelization
    bool enable_parallel = true;          ///< Enable OpenMP parallelization
    size_t parallel_threshold = 1000;     ///< Minimum points for parallelization
};

/**
 * @brief Outlier removal component for data preprocessing
 * 
 * This class implements various methods for detecting and removing outliers
 * from control point data before the main approximation algorithm.
 * 
 * Supported methods:
 * - IQR (Interquartile Range): Robust method using quartiles
 * - Z-score: Statistical method assuming normal distribution
 * - LOF (Local Outlier Factor): Density-based method for complex clusters
 */
class OutlierRemover {
public:
    /**
     * @brief Construct OutlierRemover with given configuration
     * @param config Configuration parameters
     */
    explicit OutlierRemover(const OutlierRemoverConfig& config = {});
    
    /**
     * @brief Remove outliers from points and normals
     * @param points Input control points matrix (m x n)
     * @param normals Input normals matrix (m x n)
     * @return Result containing filtered data and statistics
     */
    OutlierRemovalResult remove(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Remove outliers from points only
     * @param points Input control points matrix (m x n)
     * @return Result containing filtered data and statistics
     */
    OutlierRemovalResult remove_points(const Eigen::MatrixXd& points);
    
    /**
     * @brief Get current configuration
     * @return Const reference to current config
     */
    const OutlierRemoverConfig& get_config() const { return config_; }
    
    /**
     * @brief Get available method names
     * @return Vector of method names
     */
    static std::vector<std::string> get_method_names();

private:
    OutlierRemoverConfig config_;
    
    /**
     * @brief Remove outliers using IQR method
     */
    OutlierRemovalResult remove_iqr(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Remove outliers using Z-score method
     */
    OutlierRemovalResult remove_z_score(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Remove outliers using LOF method
     */
    OutlierRemovalResult remove_lof(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Compute centroid of points
     */
    Eigen::VectorXd compute_centroid(const Eigen::MatrixXd& points) const;
    
    /**
     * @brief Compute distances from each point to centroid
     */
    std::vector<double> compute_distances_to_centroid(
        const Eigen::MatrixXd& points,
        const Eigen::VectorXd& centroid
    ) const;
    
    /**
     * @brief Compute k-nearest neighbor distances for LOF
     */
    std::vector<std::vector<int>> compute_k_neighbors(
        const Eigen::MatrixXd& points,
        int k
    ) const;
    
    /**
     * @brief Compute LOF scores for all points
     */
    std::vector<double> compute_lof_scores(
        const Eigen::MatrixXd& points,
        const std::vector<std::vector<int>>& neighbors
    ) const;
    
    /**
     * @brief Filter points and normals based on valid indices
     */
    void filter_data(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals,
        const std::vector<int>& valid_indices,
        OutlierRemovalResult& result
    ) const;
    
    /**
     * @brief Compute statistics for removal result
     */
    void compute_statistics(
        const std::vector<double>& distances,
        OutlierRemovalResult& result
    ) const;
};

} // namespace data_loading

#endif // DATA_LOADING_OUTLIER_REMOVER_HPP
