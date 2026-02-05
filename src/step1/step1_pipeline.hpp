#pragma once

#include <memory>
#include <string>
#include "boundary_graph.hpp"
#include "hierarchy_builder.hpp"
#include "../data_loading/types.hpp"
#include "../utils/logger.hpp"

/**
 * @brief Основной пайплайн Шага 1 - ИНИЦИАЛИЗАЦИЯ
 * 
 * Отвечает за построение иерархии границ из контрольных точек.
 * 
 * Алгоритм:
 * 1. Выбор осей проекций (l₁, l₂, ..., lₙ)
 * 2. Рекурсивная кластеризация в пространствах проекций
 * 3. Построение дерева/графа областей
 * 4. Определение ориентации и доменов
 * 5. Верификация иерархии
 */

namespace step1 {

/**
 * @brief Конфигурация Шага 1
 */
struct Step1PipelineConfig {
    // Выбор осей
    std::string axes_method = "variance";  // "variance" или "conditional_variance"
    int axes_bins = 10;
    
    // Кластеризация
    std::string clustering_method = "dbscan";  // "dbscan", "kmeans"
    float dbscan_eps = 0.5f;
    int dbscan_min_samples = 5;
    int kmeans_k = 5;
    
    // Валидация осей проекций
    bool validate_axes = true;
    float axes_validation_tolerance = 1e-6f;
    
    // Общие
    bool verbose = false;
    bool validate_result = true;
};

/**
 * @brief Результат выполнения Шага 1
 */
struct Step1Result {
    std::unique_ptr<BoundaryGraph> graph;
    HierarchyStatistics statistics;
    bool success = false;
    std::string error_message;
    double total_time_ms = 0.0;
};

/**
 * @brief Основной класс пайплайна Шага 1
 */
class Step1Pipeline {
public:
    explicit Step1Pipeline(const Step1PipelineConfig& config);
    explicit Step1Pipeline(const Step1Config& config);  // из общей конфигурации
    
    /**
     * @brief Выполнение Шага 1
     * 
     * @param points облако контрольных точек (из Шага 0)
     * @param normals нормали (опционально, пока не используется)
     * @return результат построения иерархии
     */
    Step1Result run(const PointCloud& points, const std::optional<NormalCloud>& normals = std::nullopt);

    /**
     * @brief Сохранение результата в файл
     */
    bool save_to_file(const Step1Result& result, const std::string& path) const;

    /**
     * @brief Загрузка результата из файла
     */
    std::optional<Step1Result> load_from_file(const std::string& path) const;

private:
    Step1PipelineConfig config_;
    std::unique_ptr<HierarchyBuilder> builder_;
    Logger& logger_;

    Step1Result build_hierarchy(const PointCloud& points);
};

} // namespace step1
