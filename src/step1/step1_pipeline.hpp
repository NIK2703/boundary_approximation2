#pragma once

#include <memory>
#include <string>
#include "boundary_graph.hpp"
#include "hierarchy_builder.hpp"
#include "../data_loading/types.hpp"
#include "../data_loading/data_preprocessor.hpp"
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
    
    // Препроцессинг (Шаг 1.1)
    bool enable_preprocessing = true;
    bool enable_validation = true;       // Валидация данных (1.1.1)
    bool enable_outlier_removal = true;  // Удаление выбросов (1.1.2)
    std::string outlier_method = "iqr";   // "iqr", "zscore", "lof"
    double outlier_multiplier = 1.5;      // Множитель IQR
    double zscore_threshold = 3.0;       // Порог Z-score
    int lof_k = 5;                        // Параметр K для LOF
    double lof_threshold = 1.5;           // Порог LOF
    bool strict_preprocessing = false;    // Strict mode
    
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
    
    // Статистика препроцессинга
    struct PreprocessingInfo {
        bool was_applied = false;
        size_t input_points = 0;
        size_t output_points = 0;
        size_t removed_by_validation = 0;
        size_t removed_by_outliers = 0;
        double preprocessing_time_ms = 0.0;
        bool validation_passed = false;
        std::vector<std::string> validation_issues;
    } preprocessing;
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
    std::unique_ptr<data_loading::DataPreprocessor> preprocessor_;
    Logger& logger_;

    Step1Result build_hierarchy(const PointCloud& points);
    
    // Препроцессинг данных
    std::optional<PointCloud> preprocess_data(
        const PointCloud& points, 
        const std::optional<NormalCloud>& normals,
        data_loading::PreprocessingResult& preprocess_result
    );
};

} // namespace step1
