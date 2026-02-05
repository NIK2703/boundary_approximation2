#pragma once

#include <vector>
#include <Eigen/Dense>
#include <memory>
#include "../data_loading/types.hpp"

namespace step1 {

/**
 * @brief Результат кластеризации
 */
struct ClusteringResult {
    std::vector<int> labels;           // метка кластера для каждой точки (-1 для выбросов)
    int n_clusters = 0;                // количество найденных кластеров (без выбросов)
    std::vector<std::vector<int>> clusters;  // индексы точек по кластерам
    std::vector<int> core_point_indices;    // индексы core-точек
};

/**
 * @brief Параметры DBSCAN
 */
struct DBSCANParams {
    double eps = 0.5;           // максимальное расстояние между соседями
    int min_samples = 5;        // минимальное количество точек в core-окружении
    bool use_cosine = false;    // использовать косинусное расстояние (для направлений)
};

/**
 * @brief Параметры K-means
 */
struct KMeansParams {
    int k = 5;                  // количество кластеров
    int max_iterations = 100;   // максимальное число итераций
    double tolerance = 1e-4;    // допуск сходимости
    int random_seed = 42;       // seed для инициализации
    bool use_kmeans_pp = true;  // использовать k-means++ инициализацию
};

/**
 * @brief Интерфейс алгоритма кластеризации
 */
class ClusteringAlgorithm {
public:
    virtual ~ClusteringAlgorithm() = default;
    virtual ClusteringResult cluster(const Eigen::MatrixXd& points) const = 0;
};

/**
 * @brief Класс кластеризации DBSCAN
 */
class DBSCAN : public ClusteringAlgorithm {
public:
    explicit DBSCAN(const DBSCANParams& params);
    
    /**
     * @brief Выполнение кластеризации DBSCAN
     * @param points матрица точек (m × d)
     * @return результат кластеризации
     */
    ClusteringResult cluster(const Eigen::MatrixXd& points) const override;

    /**
     * @brief Построение списка соседей для всех точек
     */
    std::vector<std::vector<int>> build_neighbor_lists(const Eigen::MatrixXd& points) const;

    /**
     * @brief Вычисление расстояния между двумя точками
     */
    double distance(const Eigen::VectorXd& a, const Eigen::VectorXd& b) const;

private:
    DBSCANParams params_;

    /**
     * @brief Расширение кластера от core-точки
     */
    void expand_cluster(
        const Eigen::MatrixXd& points,
        const std::vector<std::vector<int>>& neighbor_lists,
        std::vector<int>& labels,
        int point_idx,
        int cluster_id,
        std::vector<bool>& visited
    ) const;
};

/**
 * @brief Класс кластеризации K-means
 */
class KMeans : public ClusteringAlgorithm {
public:
    explicit KMeans(const KMeansParams& params);
    
    ClusteringResult cluster(const Eigen::MatrixXd& points) const override;

private:
    KMeansParams params_;

    /**
     * @brief Инициализация центроидов (k-means++ или случайная)
     */
    Eigen::MatrixXd initialize_centroids(const Eigen::MatrixXd& points) const;

    /**
     * @brief Присвоение меток точкам
     */
    std::vector<int> assign_labels(const Eigen::MatrixXd& points, 
                                    const Eigen::MatrixXd& centroids) const;

    /**
     * @brief Пересчёт центроидов
     */
    Eigen::MatrixXd recompute_centroids(const Eigen::MatrixXd& points, 
                                         const std::vector<int>& labels,
                                         int k) const;
};

/**
 * @brief Фабрика для создания кластеризаторов
 */
class Clusterer {
public:
    enum class Method { DBSCAN, KMEANS, MEANSHIFT };

    static std::unique_ptr<ClusteringAlgorithm> create(
        Method method,
        const Step1Config& config
    );
};

} // namespace step1
