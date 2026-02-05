#pragma once

#include <memory>
#include "../data_loading/types.hpp"
#include "boundary_graph.hpp"
#include "axes_selector.hpp"
#include "clustering.hpp"

/**
 * @brief Построитель иерархии границ (Шаг 1)
 * 
 * Рекурсивно строит граф границ, разделяя пространство проекций.
 */

namespace step1 {

/**
 * @brief Конфигурация построителя
 */
struct BuilderConfig {
    // Методы
    std::string axes_method = "variance";
    int axes_bins = 10;
    
    // Кластеризация
    std::string clustering_method = "dbscan";
    float dbscan_eps = 0.5f;
    int dbscan_min_samples = 5;
    int kmeans_k = 5;
    
    // Валидация
    bool axes_validation = true;
    float axes_validation_tolerance = 1e-6f;
    
    // Логирование
    bool verbose = false;
};

/**
 * @brief Результат построения иерархии
 */
struct HierarchyBuildResult {
    std::unique_ptr<BoundaryGraph> graph;
    HierarchyStatistics statistics;
    bool success = false;
    std::string error_message;
};

/**
 * @brief Класс построения иерархии
 */
class HierarchyBuilder {
public:
    explicit HierarchyBuilder(const BuilderConfig& config);
    
    /**
     * @brief Построение полной иерархии из облака точек
     * 
     * Алгоритм:
     * 1. Выбор осей проекций l₁, l₂, ..., lₙ
     * 2. Рекурсивное построение графа:
     *    - Уровень 1: проекция на все оси кроме l₁, кластеризация
     *    - Уровень 2: для каждого кластера уровня 1: проекция на все оси кроме l₂, кластеризация
     *    - ...
     *    - Уровень n: проекция на единственную ось lₙ
     * 3. Определение ориентации (upper/lower) для каждого узла
     * 4. Вычисление доменов
     * 
     * @param points облако контрольных точек (с cluster_id из исходных данных)
     * @param projection_axes порядок осей (если пусто - будет выбран автоматически)
     * @return результат построения
     */
    HierarchyBuildResult build(
        const PointCloud& points,
        const std::vector<int>& projection_axes = {}
    );

    /**
     * @brief Рекурсивное построение одного уровня
     */
    void build_level_recursive(
        const PointCloud& all_points,
        const std::vector<int>& point_indices,
        const std::vector<int>& remaining_axes,
        int level,
        std::optional<NodeId> parent_id,
        BoundaryGraph& graph
    ) const;

    /**
     * @brief Создание узла для кластера
     */
    NodeData create_node_data(
        const PointCloud& all_points,
        const std::vector<int>& point_indices,
        const std::vector<int>& projection_axes,
        int level,
        const std::optional<NodeId>& parent_id
    ) const;

    /**
     * @brief Вычисление домена для набора точек в проекции
     */
    Domain compute_domain(
        const PointCloud& all_points,
        const std::vector<int>& point_indices,
        const std::vector<int>& projection_axes
    ) const;

    /**
     * @brief Определение ориентации узла (UPPER/LOWER)
     * 
     * Основа: среднее значение по оси l_level (текущей оси проекции)
     * Меньшие значения → LOWER, большие → UPPER
     */
    Orientation determine_orientation(
        const PointCloud& all_points,
        const std::vector<int>& point_indices,
        int projection_axis
    ) const;

    /**
     * @brief Проекция точек на заданные оси
     */
    Eigen::MatrixXd project_points(
        const PointCloud& all_points,
        const std::vector<int>& point_indices,
        const std::vector<int>& axes
    ) const;

    /**
     * @brief Верификация построенной иерархии
     */
    bool verify_hierarchy(const BoundaryGraph& graph, std::string& error_msg) const;
    
    /**
     * @brief Валидация осей проекций (Свойство 3)
     * Делегирует AxesSelector::validate_axes
     */
    bool validate_axes(const BoundaryGraph& graph, double tolerance) const;

private:
    BuilderConfig config_;
    std::unique_ptr<AxesSelector> axes_selector_;
    std::unique_ptr<ClusteringAlgorithm> clusterer_;

    mutable int node_counter_;  // для отладки
};

} // namespace step1
