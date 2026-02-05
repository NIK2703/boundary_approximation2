#include "step1/step1_pipeline.hpp"
#include <chrono>

namespace step1 {

Step1Pipeline::Step1Pipeline(const Step1PipelineConfig& config)
    : config_(config)
    , builder_(nullptr)
    , logger_(Logger::instance()) {
    // Инициализация построителя
    BuilderConfig builder_config;
    builder_config.axes_method = config_.axes_method;
    builder_config.axes_bins = config_.axes_bins;
    builder_config.clustering_method = config_.clustering_method;
    builder_config.dbscan_eps = config_.dbscan_eps;
    builder_config.dbscan_min_samples = config_.dbscan_min_samples;
    builder_config.kmeans_k = config_.kmeans_k;
    builder_config.verbose = config_.verbose;
    
    builder_ = std::make_unique<HierarchyBuilder>(builder_config);
    
    // Инициализация препроцессора, если включен
    if (config_.enable_preprocessing) {
        data_loading::DataPreprocessorConfig preproc_config;
        preproc_config.enable_validation = config_.enable_validation;
        preproc_config.enable_outlier_removal = config_.enable_outlier_removal;
        preproc_config.strict_mode = config_.strict_preprocessing;
        preproc_config.verbose = config_.verbose;
        
        // Настройка валидатора
        preproc_config.validator_config.enable_bounding_box_check = true;
        
        // Настройка удаления выбросов
        if (config_.outlier_method == "iqr") {
            preproc_config.outlier_config.method = data_loading::OutlierMethod::IQR;
            preproc_config.outlier_config.iqr_multiplier = config_.outlier_multiplier;
        } else if (config_.outlier_method == "zscore") {
            preproc_config.outlier_config.method = data_loading::OutlierMethod::Z_SCORE;
            preproc_config.outlier_config.z_threshold = config_.zscore_threshold;
        } else if (config_.outlier_method == "lof") {
            preproc_config.outlier_config.method = data_loading::OutlierMethod::LOF;
            preproc_config.outlier_config.lof_k = config_.lof_k;
            preproc_config.outlier_config.lof_threshold = config_.lof_threshold;
        } else {
            // По умолчанию IQR
            preproc_config.outlier_config.method = data_loading::OutlierMethod::IQR;
            preproc_config.outlier_config.iqr_multiplier = config_.outlier_multiplier;
        }
        
        preprocessor_ = std::make_unique<data_loading::DataPreprocessor>(preproc_config);
        
        logger_.debug("Step1Pipeline: DataPreprocessor initialized with method: " + config_.outlier_method);
    }
}

Step1Pipeline::Step1Pipeline(const Step1Config& config)
    : Step1Pipeline(Step1PipelineConfig{}) {
    // Преобразование Step1Config в Step1PipelineConfig
    config_.axes_method = config.axes_method;
    config_.axes_bins = config.axes_bins;
    config_.clustering_method = config.clustering_method;
    config_.dbscan_eps = config.dbscan_eps;
    config_.dbscan_min_samples = config.dbscan_min_samples;
    config_.kmeans_k = config.kmeans_k;
    config_.validate_axes = config.axes_validation;
    config_.axes_validation_tolerance = config.axes_validation_tolerance;
    
    // Препроцессинг (из Step1Config)
    config_.enable_preprocessing = config.enable_preprocessing;
    config_.enable_validation = config.enable_validation;
    config_.enable_outlier_removal = config.enable_outlier_removal;
    config_.outlier_method = config.outlier_method;
    config_.outlier_multiplier = config.outlier_multiplier;
    config_.zscore_threshold = config.zscore_threshold;
    config_.lof_k = config.lof_k;
    config_.lof_threshold = config.lof_threshold;
    config_.strict_preprocessing = config.strict_preprocessing;
    
    config_.verbose = false;
    config_.validate_result = true;
    
    // Переинициализировать препроцессор с новой конфигурацией
    if (config_.enable_preprocessing && !config.enable_preprocessing) {
        preprocessor_ = nullptr;
    } else if (config_.enable_preprocessing) {
        data_loading::DataPreprocessorConfig preproc_config;
        preproc_config.enable_validation = config_.enable_validation;
        preproc_config.enable_outlier_removal = config_.enable_outlier_removal;
        preproc_config.strict_mode = config_.strict_preprocessing;
        preproc_config.verbose = config_.verbose;
        
        preproc_config.validator_config.enable_bounding_box_check = true;
        
        if (config_.outlier_method == "iqr") {
            preproc_config.outlier_config.method = data_loading::OutlierMethod::IQR;
            preproc_config.outlier_config.iqr_multiplier = config_.outlier_multiplier;
        } else if (config_.outlier_method == "zscore") {
            preproc_config.outlier_config.method = data_loading::OutlierMethod::Z_SCORE;
            preproc_config.outlier_config.z_threshold = config_.zscore_threshold;
        } else if (config_.outlier_method == "lof") {
            preproc_config.outlier_config.method = data_loading::OutlierMethod::LOF;
            preproc_config.outlier_config.lof_k = config_.lof_k;
            preproc_config.outlier_config.lof_threshold = config_.lof_threshold;
        } else {
            preproc_config.outlier_config.method = data_loading::OutlierMethod::IQR;
            preproc_config.outlier_config.iqr_multiplier = config_.outlier_multiplier;
        }
        
        preprocessor_ = std::make_unique<data_loading::DataPreprocessor>(preproc_config);
    }
}

Step1Result Step1Pipeline::run(const PointCloud& points, const std::optional<NormalCloud>& normals) {
    Step1Result result;
    auto start_time = std::chrono::high_resolution_clock::now();

    logger_.info("Starting Step 1: Initialization");
    logger_.debug("Points: " + std::to_string(points.n_points) + 
                  ", dimensions: " + std::to_string(points.n_dimensions));

    try {
        PointCloud points_to_process = points;
        std::optional<NormalCloud> normals_to_process = normals;
        
        // Шаг 1.1: Препроцессинг данных
        if (config_.enable_preprocessing && preprocessor_) {
            logger_.info("Step 1.1: Data preprocessing (validation + outlier removal)");
            
            data_loading::PreprocessingResult preprocess_result;
            auto processed = preprocess_data(points, normals, preprocess_result);
            
            if (!processed.has_value()) {
                result.success = false;
                result.error_message = "Preprocessing failed: " + preprocess_result.error_message;
                logger_.error("Step 1 failed: " + result.error_message);
                return result;
            }
            
            points_to_process = std::move(processed.value());
            
            // Обновить нормали если они были
            if (normals.has_value() && preprocess_result.normals.rows() > 0) {
                NormalCloud new_normals;
                new_normals.n_points = preprocess_result.normals.rows();
                new_normals.n_dimensions = preprocess_result.normals.cols();
                new_normals.normals.resize(new_normals.n_points);
                for (int i = 0; i < new_normals.n_points; ++i) {
                    new_normals.normals[i] = preprocess_result.normals.row(i);
                }
                normals_to_process = new_normals;
            }
            
            // Заполнить информацию о препроцессинге в результате
            result.preprocessing.was_applied = true;
            result.preprocessing.input_points = preprocess_result.statistics.input_point_count;
            result.preprocessing.output_points = preprocess_result.statistics.output_point_count;
            result.preprocessing.removed_by_validation = preprocess_result.statistics.removed_by_validation;
            result.preprocessing.removed_by_outliers = preprocess_result.statistics.removed_by_outliers;
            result.preprocessing.preprocessing_time_ms = preprocess_result.statistics.total_time_ms;
            result.preprocessing.validation_passed = preprocess_result.validation_passed;
            
            for (const auto& issue : preprocess_result.validation_issues) {
                result.preprocessing.validation_issues.push_back(issue.message);
            }
            
            logger_.info("Preprocessing: " + std::to_string(result.preprocessing.input_points) + 
                        " -> " + std::to_string(result.preprocessing.output_points) + " points");
            logger_.info("  Removed: " + std::to_string(result.preprocessing.removed_by_validation) + 
                        " (validation), " + std::to_string(result.preprocessing.removed_by_outliers) + 
                        " (outliers), time: " + std::to_string(result.preprocessing.preprocessing_time_ms) + " ms");
        }
        
        // Построение иерархии
        auto build_result = builder_->build(points_to_process);
        
        if (!build_result.success) {
            result.success = false;
            result.error_message = build_result.error_message;
            logger_.error("Step 1 failed: " + result.error_message);
            return result;
        }

        result.graph = std::move(build_result.graph);
        result.statistics = build_result.statistics;
        result.success = true;

        // Валидация осей проекций (если включено)
        if (config_.validate_axes && result.graph) {
            if (!builder_->validate_axes(*result.graph, config_.axes_validation_tolerance)) {
                logger_.warn("Axes validation failed: projection axes may not be optimal");
                // Не фатальная ошибка, только предупреждение
            } else {
                logger_.debug("Axes validation passed");
            }
        }

        // Логирование статистики
        logger_.info("Hierarchy built successfully:");
        logger_.info("  Total nodes: " + std::to_string(result.statistics.total_nodes));
        logger_.info("  Levels: " + std::to_string(result.statistics.max_level));
        for (size_t i = 0; i < result.statistics.nodes_per_level.size(); ++i) {
            logger_.debug("  Level " + std::to_string(i+1) + ": " + 
                         std::to_string(result.statistics.nodes_per_level[i]) + " nodes");
        }

    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = e.what();
        logger_.error("Step 1 exception: " + std::string(e.what()));
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;
    result.total_time_ms = elapsed.count() * 1000.0;

    logger_.info("Step 1 completed in " + std::to_string(result.total_time_ms) + " ms");
    return result;
}

std::optional<PointCloud> Step1Pipeline::preprocess_data(
    const PointCloud& points, 
    const std::optional<NormalCloud>& normals,
    data_loading::PreprocessingResult& preprocess_result
) {
    // Преобразовать PointCloud в матрицу
    Eigen::MatrixXd points_matrix = points.coordinates_matrix();
    
    Eigen::MatrixXd normals_matrix;
    if (normals.has_value()) {
        normals_matrix = normals->normals_matrix();
    } else {
        normals_matrix = Eigen::MatrixXd::Zero(points_matrix.rows(), points_matrix.cols());
    }
    
    // Выполнить препроцессинг
    preprocess_result = preprocessor_->process(points_matrix, normals_matrix);
    
    if (!preprocess_result.success) {
        logger_.error("Preprocessing failed: " + preprocess_result.error_message);
        return std::nullopt;
    }
    
    // Преобразовать результат обратно в PointCloud
    PointCloud result_cloud;
    result_cloud.n_points = static_cast<int>(preprocess_result.points.rows());
    result_cloud.n_dimensions = preprocess_result.points.cols();
    result_cloud.points.resize(result_cloud.n_points);
    
    for (int i = 0; i < result_cloud.n_points; ++i) {
        int original_idx = preprocess_result.valid_indices[i];
        if (original_idx >= 0 && original_idx < static_cast<int>(points.points.size())) {
            result_cloud.points[i] = points.points[original_idx];
            result_cloud.points[i].coordinates = preprocess_result.points.row(i);
        } else {
            result_cloud.points[i] = Point(i, preprocess_result.points.row(i), -1, 1.0);
        }
    }
    
    return result_cloud;
}

bool Step1Pipeline::save_to_file(const Step1Result& result, const std::string& path) const {
    // Пока не реализовано
    logger_.warn("save_to_file not implemented yet");
    return false;
}

std::optional<Step1Result> Step1Pipeline::load_from_file(const std::string& path) const {
    // Пока не реализовано
    logger_.warn("load_from_file not implemented yet");
    return std::nullopt;
}

} // namespace step1
