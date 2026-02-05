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
    config_.verbose = false;
    config_.validate_result = true;
}

Step1Result Step1Pipeline::run(const PointCloud& points, const std::optional<NormalCloud>& normals) {
    Step1Result result;
    auto start_time = std::chrono::high_resolution_clock::now();

    logger_.info("Starting Step 1: Initialization");
    logger_.debug("Points: " + std::to_string(points.n_points) + 
                  ", dimensions: " + std::to_string(points.n_dimensions));

    try {
        // Построение иерархии
        auto build_result = builder_->build(points);
        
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
