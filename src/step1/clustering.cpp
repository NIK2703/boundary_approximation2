#include "step1/clustering.hpp"
#include <random>
#include <algorithm>
#include <queue>
#include <limits>
#include <cmath>

namespace step1 {

DBSCAN::DBSCAN(const DBSCANParams& params) : params_(params) {}

ClusteringResult DBSCAN::cluster(const Eigen::MatrixXd& points) const {
    const int m = points.rows();
    const int d = points.cols();

    ClusteringResult result;
    result.labels.assign(m, -1);  // -1 =未visited/выброс
    result.clusters.clear();
    result.core_point_indices.clear();

    // Построение списков соседей
    auto neighbor_lists = build_neighbor_lists(points);

    // Поиск core-точек
    std::vector<bool> is_core(m, false);
    for (int i = 0; i < m; ++i) {
        if (static_cast<int>(neighbor_lists[i].size()) >= params_.min_samples) {
            is_core[i] = true;
            result.core_point_indices.push_back(i);
        }
    }

    int cluster_id = 0;
    std::vector<bool> visited(m, false);

    // Основной цикл: для каждой точки
    for (int i = 0; i < m; ++i) {
        if (visited[i]) continue;
        visited[i] = true;

        if (!is_core[i]) {
            continue;  // не core-точка, пропускаем
        }

        // Начинаем новый кластер
        result.clusters.emplace_back();
        int current_cluster = cluster_id++;

        // BFS/DFS для расширения кластера
        std::queue<int> q;
        q.push(i);
        result.labels[i] = current_cluster;
        result.clusters.back().push_back(i);

        while (!q.empty()) {
            int current = q.front();
            q.pop();

            for (int neighbor : neighbor_lists[current]) {
                if (!visited[neighbor]) {
                    visited[neighbor] = true;
                    result.labels[neighbor] = current_cluster;
                    result.clusters.back().push_back(neighbor);

                    if (is_core[neighbor]) {
                        q.push(neighbor);
                    }
                } else if (result.labels[neighbor] == -1) {
                    // Border-точка, уже посещена, но ещё не в кластере
                    result.labels[neighbor] = current_cluster;
                    result.clusters.back().push_back(neighbor);
                }
            }
        }
    }

    result.n_clusters = cluster_id;
    return result;
}

std::vector<std::vector<int>> DBSCAN::build_neighbor_lists(const Eigen::MatrixXd& points) const {
    const int m = points.rows();
    std::vector<std::vector<int>> neighbor_lists(m);

    // Полный перебор (O(m²)) - для небольших m (< 10^4)
    // Для больших m нужно KD-дерево или GPU
    #pragma omp parallel for
    for (int i = 0; i < m; ++i) {
        const auto& pi = points.row(i);
        for (int j = 0; j < m; ++j) {
            if (i == j) continue;
            double dist = distance(pi, points.row(j));
            if (dist <= params_.eps) {
                neighbor_lists[i].push_back(j);
            }
        }
    }

    return neighbor_lists;
}

double DBSCAN::distance(const Eigen::VectorXd& a, const Eigen::VectorXd& b) const {
    if (params_.use_cosine) {
        // Косинусное расстояние: 1 - (a·b)/(|a||b|)
        double dot = a.dot(b);
        double norm_a = a.norm();
        double norm_b = b.norm();
        if (norm_a < 1e-12 || norm_b < 1e-12) return 1.0;
        return 1.0 - dot / (norm_a * norm_b);
    } else {
        // Евклидово расстояние
        return (a - b).norm();
    }
}

// ==================== K-means ====================

KMeans::KMeans(const KMeansParams& params) : params_(params) {}

ClusteringResult KMeans::cluster(const Eigen::MatrixXd& points) const {
    const int m = points.rows();
    const int d = points.cols();

    ClusteringResult result;
    result.labels.assign(m, -1);

    // Инициализация центроидов
    Eigen::MatrixXd centroids = initialize_centroids(points);  // k × d

    double prev_inertia = std::numeric_limits<double>::max();

    for (int iter = 0; iter < params_.max_iterations; ++iter) {
        // Присвоение меток
        result.labels = assign_labels(points, centroids);

        // Пересчёт центроидов
        Eigen::MatrixXd new_centroids = recompute_centroids(points, result.labels, params_.k);

        // Проверка сходимости (смещение центроидов)
        double shift = (centroids - new_centroids).norm();
        centroids = new_centroids;

        if (shift < params_.tolerance) {
            break;
        }
    }

    // Формирование результата
    result.n_clusters = params_.k;
    result.clusters.resize(params_.k);
    for (int i = 0; i < m; ++i) {
        if (result.labels[i] >= 0 && result.labels[i] < params_.k) {
            result.clusters[result.labels[i]].push_back(i);
        }
    }

    return result;
}

Eigen::MatrixXd KMeans::initialize_centroids(const Eigen::MatrixXd& points) const {
    const int m = points.rows();
    const int d = points.cols();

    std::mt19937 rng(params_.random_seed);
    std::uniform_int_distribution<int> dist(0, m - 1);

    Eigen::MatrixXd centroids(params_.k, d);

    if (params_.use_kmeans_pp) {
        // K-means++ инициализация
        // 1. Случайный первый центроид
        int first = dist(rng);
        centroids.row(0) = points.row(first);

        // 2. Для каждого следующего: выбираем с вероятностью пропорциональной D²
        for (int c = 1; c < params_.k; ++c) {
            std::vector<double> distances(m);
            double total = 0.0;
            for (int i = 0; i < m; ++i) {
                double min_dist = std::numeric_limits<double>::max();
                for (int j = 0; j < c; ++j) {
                    double d = (points.row(i) - centroids.row(j)).norm();
                    if (d < min_dist) min_dist = d;
                }
                distances[i] = min_dist * min_dist;
                total += distances[i];
            }

            std::uniform_real_distribution<double> prob_dist(0.0, total);
            double r = prob_dist(rng);
            double cumulative = 0.0;
            int chosen = 0;
            for (int i = 0; i < m; ++i) {
                cumulative += distances[i];
                if (cumulative >= r) {
                    chosen = i;
                    break;
                }
            }
            centroids.row(c) = points.row(chosen);
        }
    } else {
        // Простая случайная инициализация
        for (int c = 0; c < params_.k; ++c) {
            int idx = dist(rng);
            centroids.row(c) = points.row(idx);
        }
    }

    return centroids;
}

std::vector<int> KMeans::assign_labels(const Eigen::MatrixXd& points, 
                                        const Eigen::MatrixXd& centroids) const {
    const int m = points.rows();
    const int k = centroids.rows();

    std::vector<int> labels(m);

    #pragma omp parallel for
    for (int i = 0; i < m; ++i) {
        const auto& pi = points.row(i);
        double min_dist = std::numeric_limits<double>::max();
        int best_label = -1;
        for (int c = 0; c < k; ++c) {
            double dist = (pi - centroids.row(c)).norm();
            if (dist < min_dist) {
                min_dist = dist;
                best_label = c;
            }
        }
        labels[i] = best_label;
    }

    return labels;
}

Eigen::MatrixXd KMeans::recompute_centroids(const Eigen::MatrixXd& points, 
                                             const std::vector<int>& labels,
                                             int k) const {
    const int d = points.cols();
    Eigen::MatrixXd centroids = Eigen::MatrixXd::Zero(k, d);
    std::vector<int> counts(k, 0);

    for (int i = 0; i < static_cast<int>(labels.size()); ++i) {
        int label = labels[i];
        if (label >= 0 && label < k) {
            centroids.row(label) += points.row(i);
            counts[label]++;
        }
    }

    for (int c = 0; c < k; ++c) {
        if (counts[c] > 0) {
            centroids.row(c) /= counts[c];
        } else {
            // Пустой кластер: переинициализируем случайной точкой
            static std::mt19937 rng(42);
            int idx = std::uniform_int_distribution<int>(0, points.rows() - 1)(rng);
            centroids.row(c) = points.row(idx);
        }
    }

    return centroids;
}

// ==================== Clusterer ====================

std::unique_ptr<ClusteringAlgorithm> Clusterer::create(
    Method method, const Step1Config& config) {
    switch (method) {
        case Method::DBSCAN: {
            DBSCANParams params;
            params.eps = config.dbscan_eps;
            params.min_samples = config.dbscan_min_samples;
            return std::make_unique<DBSCAN>(params);
        }
        case Method::KMEANS: {
            KMeansParams params;
            params.k = config.kmeans_k;
            params.random_seed = config.random_seed;
            return std::make_unique<KMeans>(params);
        }
        default:
            throw std::invalid_argument("Unsupported clustering method");
    }
}

} // namespace step1
