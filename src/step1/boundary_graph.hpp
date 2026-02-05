#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <optional>
#include <unordered_set>
#include <Eigen/Dense>

namespace step1 {

// Forward declarations
struct NodeId;
struct NodeData;
struct Domain;
enum class Orientation;

// Вспомогательная функция для преобразования NodeId в строку
// Объявляем до использования в BoundaryGraph::add_node
std::string to_string(const NodeId& id);

/**
 * @brief Ориентация границы (верхняя/нижняя)
 */
enum class Orientation {
    UPPER = 0,  // p=0, верхняя граница: A(x') ≥ xₗ
    LOWER = 1   // p=1, нижняя граница: A(x') ≤ xₗ
};

/**
 * @brief Идентификатор узла графа
 * 
 * Уникальный идентификатор, определяющий границу между областями Θᵢ и Θⱼ
 * с заданными индексами проекций q₁, q₂, ..., qₛ (s = уровень - 1)
 */
struct NodeId {
    int i;                    // индекс области Θᵢ
    int j;                    // индекс соседней области Θⱼ
    std::vector<int> q;      // индексы проекций [q₁, q₂, ..., qₛ]

    NodeId() = default;
    NodeId(int i, int j, std::vector<int> q)
        : i(i), j(j), q(std::move(q)) {}

    // Для уровня 1: q пустой
    static NodeId level1(int i, int j) {
        return NodeId(i, j, {});
    }

    // Для уровня s>1: добавляем q_s
    NodeId with_next_q(int next_q) const {
        std::vector<int> new_q = q;
        new_q.push_back(next_q);
        return NodeId(i, j, new_q);
    }

    int level() const { return static_cast<int>(q.size()) + 1; }

    bool operator==(const NodeId& other) const;
    bool operator!=(const NodeId& other) const { return !(*this == other); }

    // Для использования в unordered_map
    size_t hash() const;
};

/**
 * @brief Хэш-функция для NodeId
 */
struct NodeIdHash {
    size_t operator()(const NodeId& id) const {
        size_t h1 = std::hash<int>{}(id.i);
        size_t h2 = std::hash<int>{}(id.j);
        size_t h = h1;
        h ^= h2 + 0x9e3779b9 + (h << 6) + (h >> 2);
        for (int q_val : id.q) {
            size_t hq = std::hash<int>{}(q_val);
            h ^= hq + 0x9e3779b9 + (h << 6) + (h >> 2);
        }
        return h;
    }
};

inline bool NodeId::operator==(const NodeId& other) const {
    return i == other.i && j == other.j && q == other.q;
}

/**
 * @brief Домен (прямоугольник в E_{n-s})
 */
struct Domain {
    Eigen::VectorXd min;   // нижние границы по каждой координате
    Eigen::VectorXd max;   // верхние границы

    Domain() = default;
    Domain(int dim) : min(Eigen::VectorXd::Zero(dim)), max(Eigen::VectorXd::Zero(dim)) {}
    Domain(const Eigen::VectorXd& min_vec, const Eigen::VectorXd& max_vec)
        : min(min_vec), max(max_vec) {
        if (min.size() != max.size()) {
            throw std::invalid_argument("Domain: min and max must have same dimension");
        }
    }

    int dimensionality() const { return min.size(); }

    /**
     * @brief Объём домена (произведение длин интервалов)
     */
    double volume() const {
        double vol = 1.0;
        for (int d = 0; d < dimensionality(); ++d) {
            vol *= (max[d] - min[d]);
        }
        return vol;
    }

    /**
     * @brief Проверка, содержит ли точка внутри домена (с допуском)
     */
    bool contains(const Eigen::VectorXd& point, double tolerance = 1e-9) const {
        for (int d = 0; d < dimensionality(); ++d) {
            if (point[d] < min[d] - tolerance || point[d] > max[d] + tolerance) {
                return false;
            }
        }
        return true;
    }

    /**
     * @brief Проверка пересечения с другим доменом
     */
    bool intersects(const Domain& other, double tolerance = 1e-9) const {
        for (int d = 0; d < dimensionality(); ++d) {
            if (min[d] > other.max[d] + tolerance || max[d] < other.min[d] - tolerance) {
                return false;
            }
        }
        return true;
    }
};

/**
 * @brief Данные узла графа
 */
struct NodeData {
    NodeId id;                    // идентификатор
    int level;                   // уровень иерархии (1..n)
    std::optional<NodeId> parent_id;  // идентификатор родителя (пустой для корня)
    std::vector<NodeId> children_ids;  // идентификаторы детей

    Domain domain;               // Ωᵢq₁...qₛ - домен в E_{n-s}
    Orientation orientation;     // UPPER (p=0) или LOWER (p=1)

    std::vector<int> point_indices;  // индексы исходных контрольных точек

    NodeData() = default;
    NodeData(NodeId id, int level, Domain domain, Orientation orientation)
        : id(std::move(id)), level(level), domain(std::move(domain)), orientation(orientation) {}
};

/**
 * @brief Граф границ (основная структура результата Шага 1)
 */
struct BoundaryGraph {
    // Метаданные
    int n_dimensions = 0;                    // n
    std::vector<int> projection_axes;        // [l₁, l₂, ..., lₙ] - перестановка [0..n-1]

    // Узлы графа: NodeId -> NodeData
    std::unordered_map<NodeId, NodeData, NodeIdHash> nodes;

    // Индексация по уровням (1..n) для быстрого доступа
    std::vector<std::vector<NodeId>> level_nodes;

    BoundaryGraph() = default;
    explicit BoundaryGraph(int n_dim) : n_dimensions(n_dim) {
        projection_axes.resize(n_dim);
        level_nodes.resize(n_dim);  // уровни 0..n-1, но используем 1..n
    }

    /**
     * @brief Получить все узлы заданного уровня
     */
    const std::vector<NodeId>& get_nodes_at_level(int level) const {
        if (level < 1 || level > n_dimensions) {
            throw std::out_of_range("Level must be in [1, " + std::to_string(n_dimensions) + "]");
        }
        return level_nodes[level - 1];
    }

    /**
     * @brief Добавить узел в граф
     */
    void add_node(const NodeId& id, NodeData data) {
        if (nodes.find(id) != nodes.end()) {
            throw std::runtime_error("Node already exists: " + to_string(id));
        }
        nodes[id] = std::move(data);
        if (data.level >= 1 && data.level <= n_dimensions) {
            level_nodes[data.level - 1].push_back(id);
        }
    }

    /**
     * @brief Общее количество узлов
     */
    size_t total_nodes() const { return nodes.size(); }

    /**
     * @brief Проверка, что домены узлов на заданном уровне не пересекаются
     * 
     * @param level Уровень иерархии (1..n_dimensions)
     * @param tolerance Допуск для сравнения
     * @return true если все домены не пересекаются
     */
    bool verify_non_overlapping(int level, double tolerance = 1e-6) const {
        if (level < 1 || level > n_dimensions) {
            throw std::out_of_range("Level out of range: " + std::to_string(level));
        }
        
        const auto& nodes_at_level = get_nodes_at_level(level);
        if (nodes_at_level.empty()) {
            return true;  // пустой уровень - нет пересечений
        }
        
        // Размерность домена для этого уровня: n - level
        int domain_dims = n_dimensions - level;
        if (domain_dims <= 0) {
            return true;  // на последнем уровне домены 0-мерные
        }
        
        // Попарная проверка всех доменов
        for (size_t i = 0; i < nodes_at_level.size(); ++i) {
            const NodeData& node_i = nodes.at(nodes_at_level[i]);
            for (size_t j = i + 1; j < nodes_at_level.size(); ++j) {
                const NodeData& node_j = nodes.at(nodes_at_level[j]);
                
                // Проверяем пересечение по каждой координате
                bool overlap = true;
                for (int d = 0; d < domain_dims; ++d) {
                    if (node_i.domain.max[d] < node_j.domain.min[d] - tolerance ||
                        node_j.domain.max[d] < node_i.domain.min[d] - tolerance) {
                        overlap = false;
                        break;
                    }
                }
                
                if (overlap) {
                    return false;  // найдено пересечение
                }
            }
        }
        
        return true;
    }

    /**
     * @brief Проверка целостности графа (базовая)
     */
    bool is_valid() const {
        // Проверяем, что все родители существуют
        for (const auto& [id, data] : nodes) {
            if (data.parent_id.has_value()) {
                if (nodes.find(data.parent_id.value()) == nodes.end()) {
                    return false;
                }
            }
        }
        return true;
    }
};

/**
 * @brief Статистика построения иерархии
 */
struct HierarchyStatistics {
    size_t total_nodes = 0;
    int max_level = 0;
    std::vector<size_t> nodes_per_level;      // nodes_per_level[l] = узлов на уровне l+1
    std::vector<size_t> points_per_level;     // общее количество точек на каждом уровне (с учётом дублирования)
    std::vector<double> avg_domain_volume;    // средний объём домена на уровне
    double total_build_time_ms = 0.0;
};

// Вспомогательная функция для преобразования NodeId в строку
inline std::string to_string(const NodeId& id) {
    std::string s = "(" + std::to_string(id.i) + "," + std::to_string(id.j) + ")";
    if (!id.q.empty()) {
        s += "[";
        for (size_t i = 0; i < id.q.size(); ++i) {
            if (i > 0) s += ",";
            s += std::to_string(id.q[i]);
        }
        s += "]";
    }
    return s;
}

} // namespace step1
