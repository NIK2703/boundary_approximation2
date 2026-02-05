#include "data_preprocessor.hpp"
#include "../utils/logger.hpp"
#include "../utils/timer.hpp"
#include <algorithm>

namespace data_loading {

DataPreprocessor::DataPreprocessor(const DataPreprocessorConfig& config)
    : config_(config) {}

PreprocessingResult DataPreprocessor::process(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    PreprocessingResult result;
    Timer total_timer;
    total_timer.reset();
    
    auto& logger = Logger::instance();
    
    if (config_.verbose) {
        logger.info("DataPreprocessor: processing " + std::to_string(points.rows()) + 
                   " points, " + std::to_string(points.cols()) + " dimensions");
    }
    
    // Шаг 1: Валидация
    std::vector<DataValidator::ValidationIssue> validation_issues;
    if (config_.enable_validation) {
        if (config_.verbose) {
            logger.debug("DataPreprocessor: running validation");
        }
        validation_issues = validate(points, normals);
        
        // Проверка на фатальные ошибки
        bool has_fatal = false;
        for (const auto& issue : validation_issues) {
            if (issue.severity == DataValidator::ValidationResult::ERROR) {
                has_fatal = true;
                break;
            }
        }
        
        if (has_fatal && config_.strict_mode) {
            result.success = false;
            result.error_message = "Validation failed in strict mode";
            logger.error("DataPreprocessor: " + result.error_message);
            return result;
        }
    }
    
    result.validation_issues = validation_issues;
    result.validation_passed = validation_issues.empty();
    
    // Шаг 2: Удаление выбросов
    Eigen::MatrixXd points_to_process = points;
    Eigen::MatrixXd normals_to_process = normals;
    
    std::vector<int> validated_indices;
    if (config_.enable_validation && !validation_issues.empty()) {
        // Найти индексы валидных точек
        size_t n = points.rows();
        std::vector<char> valid_mask(n, 1);
        for (const auto& issue : validation_issues) {
            if (issue.point_index >= 0 && 
                issue.severity == DataValidator::ValidationResult::ERROR &&
                issue.category != "dimension") {
                if (static_cast<size_t>(issue.point_index) < n) {
                    valid_mask[issue.point_index] = 0;
                    result.statistics.removed_by_validation++;
                }
            }
        }
        
        // Собрать валидные индексы
        for (size_t i = 0; i < n; ++i) {
            if (valid_mask[i]) {
                validated_indices.push_back(static_cast<int>(i));
            }
        }
        
        // Отфильтровать данные
        if (!validated_indices.empty()) {
            points_to_process.resize(validated_indices.size(), points.cols());
            normals_to_process.resize(validated_indices.size(), normals.cols());
            for (size_t i = 0; i < validated_indices.size(); ++i) {
                points_to_process.row(i) = points.row(validated_indices[i]);
                normals_to_process.row(i) = normals.row(validated_indices[i]);
            }
        } else {
            // Все точки отфильтрованы
            result.success = false;
            result.error_message = "All points filtered by validation";
            logger.error("DataPreprocessor: " + result.error_message);
            return result;
        }
    }
    
    OutlierRemovalResult outlier_result;
    if (config_.enable_outlier_removal) {
        if (config_.verbose) {
            logger.debug("DataPreprocessor: removing outliers using method " + 
                        std::to_string(static_cast<int>(config_.outlier_config.method)));
        }
        outlier_result = remove_outliers(points_to_process, normals_to_process);
        
        result.outlier_removed_count = outlier_result.removed_count;
        result.outlier_statistics = outlier_result.statistics;
    } else {
        // Просто копируем данные без изменений
        outlier_result.filtered_points = points_to_process;
        outlier_result.filtered_normals = normals_to_process;
        outlier_result.removed_count = 0;
        for (int i = 0; i < static_cast<int>(points_to_process.rows()); ++i) {
            outlier_result.valid_indices.push_back(i);
        }
    }
    
    // Шаг 3: Объединить результаты
    combine_results(points, normals, validation_issues, outlier_result, result);
    
    // Статистика времени
    result.statistics.total_time_ms = total_timer.elapsed_ms();
    
    if (config_.verbose) {
        double outlier_ratio = 0.0;
        if (result.statistics.input_point_count > 0) {
            outlier_ratio = static_cast<double>(result.statistics.removed_by_validation + 
                                                result.statistics.removed_by_outliers) / 
                           static_cast<double>(result.statistics.input_point_count);
        }
        logger.info("DataPreprocessor: completed in " + 
                   std::to_string(result.statistics.total_time_ms) + " ms");
        logger.info("  Input: " + std::to_string(result.statistics.input_point_count) + 
                   " points, Output: " + std::to_string(result.statistics.output_point_count));
        if (config_.enable_validation) {
            logger.info("  Validation: " + std::to_string(result.statistics.removed_by_validation) + 
                       " removed, " + std::to_string(validation_issues.size()) + " issues");
        }
        if (config_.enable_outlier_removal) {
            logger.info("  Outliers: " + std::to_string(result.outlier_removed_count) + 
                       " removed (" + std::to_string(outlier_ratio * 100) + "%)");
        }
    }
    
    return result;
}

PreprocessingResult DataPreprocessor::process(
    const PointCloud& points,
    const std::optional<NormalCloud>& normals
) {
    // Преобразовать PointCloud в матрицу
    Eigen::MatrixXd points_matrix = points.coordinates_matrix();
    
    Eigen::MatrixXd normals_matrix;
    if (normals.has_value()) {
        normals_matrix = normals->normals_matrix();
    } else {
        normals_matrix = Eigen::MatrixXd::Zero(points_matrix.rows(), points_matrix.cols());
    }
    
    // Обработать
    PreprocessingResult result = process(points_matrix, normals_matrix);
    
    return result;
}

std::vector<DataValidator::ValidationIssue> DataPreprocessor::validate(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    // Создать временную конфигурацию
    PipelineConfig config;
    PointCloud cloud;
    cloud.n_points = points.rows();
    cloud.n_dimensions = points.cols();
    cloud.points.resize(cloud.n_points);
    for (int i = 0; i < cloud.n_points; ++i) {
        cloud.points[i] = Point(i, points.row(i), 0, 1.0);
    }
    
    NormalCloud normal_cloud;
    normal_cloud.n_points = normals.rows();
    normal_cloud.n_dimensions = normals.cols();
    normal_cloud.normals.resize(normal_cloud.n_points);
    for (int i = 0; i < normal_cloud.n_points; ++i) {
        normal_cloud.normals[i] = normals.row(i);
    }
    
    std::vector<DataValidator::ValidationIssue> issues;
    
    // Валидация точек
    auto point_issues = DataValidator::validate_points(config, cloud);
    issues.insert(issues.end(), point_issues.begin(), point_issues.end());
    
    // Валидация нормалей
    auto normal_issues = DataValidator::validate_normals(config, cloud, normal_cloud);
    issues.insert(issues.end(), normal_issues.begin(), normal_issues.end());
    
    // Валидация bounding box (вычисляем вручную)
    if (config_.validator_config.enable_bounding_box_check && points.rows() > 0) {
        Eigen::VectorXd min_bound = points.colwise().minCoeff();
        Eigen::VectorXd max_bound = points.colwise().maxCoeff();
        
        auto bb_issues = DataValidator::validate_bounding_box(
            cloud, min_bound, max_bound, config_.validator_config);
        issues.insert(issues.end(), bb_issues.begin(), bb_issues.end());
    }
    
    return issues;
}

OutlierRemovalResult DataPreprocessor::remove_outliers(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    OutlierRemover remover(config_.outlier_config);
    return remover.remove(points, normals);
}

void DataPreprocessor::combine_results(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals,
    const std::vector<DataValidator::ValidationIssue>& validation_issues,
    const OutlierRemovalResult& outlier_result,
    PreprocessingResult& result
) const {
    result.statistics.input_point_count = points.rows();
    result.statistics.output_point_count = outlier_result.filtered_points.rows();
    
    result.points = outlier_result.filtered_points;
    result.normals = outlier_result.filtered_normals;
    result.valid_indices = outlier_result.valid_indices;
    
    // Вычислить removed_indices
    size_t n = points.rows();
    std::vector<char> is_valid(n, 1);
    for (int idx : outlier_result.valid_indices) {
        if (idx >= 0 && static_cast<size_t>(idx) < n) {
            is_valid[idx] = 0;
        }
    }
    
    for (size_t i = 0; i < n; ++i) {
        if (!is_valid[i]) {
            result.removed_indices.push_back(static_cast<int>(i));
        }
    }
    
    // Вычислить ratio (не сохраняем в result, так как это поле не существует)
    double outlier_ratio = 0.0;
    if (result.statistics.input_point_count > 0) {
        outlier_ratio = static_cast<double>(result.statistics.removed_by_validation + 
                                            result.statistics.removed_by_outliers) / 
                       static_cast<double>(result.statistics.input_point_count);
    }
}

std::vector<std::string> DataPreprocessor::get_outlier_method_names() {
    return OutlierRemover::get_method_names();
}

} // namespace data_loading
