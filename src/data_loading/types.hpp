#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <optional>
#include <stdexcept>
#include <Eigen/Dense>
#include <nlohmann/json.hpp>

// ==================== Перечисления ====================

/**
 * @brief Политика обработки ошибок при загрузке и валидации данных
 */
enum class ErrorHandlingPolicy {
    STRICT,       ///< Бросать исключение при любой ошибке валидации
    TOLERANT,     ///< Логировать ошибки, но продолжать загрузку
    SKIP_INVALID  ///< Пропускать некорректные данные (в разработке)
};

/**
 * @brief Уровни логирования
 */
enum class LogLevel {
    DEBUG,   ///< Подробная отладка
    INFO,    ///< Информационные сообщения
    WARN,    ///< Предупреждения (не фатальные ошибки)
    ERROR    ///< Фатальные ошибки
};

// ==================== Исключения ====================

/**
 * @brief Базовый класс исключений для модуля загрузки данных
 */
class DataLoaderException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/**
 * @brief Файл не найден
 */
class FileNotFoundError : public DataLoaderException {
public:
    explicit FileNotFoundError(const std::string& path)
        : DataLoaderException("File not found: " + path) {}
};

/**
 * @brief Ошибка формата данных
 */
class DataFormatError : public DataLoaderException {
public:
    explicit DataFormatError(const std::string& msg) : DataLoaderException(msg) {}
};

/**
 * @brief Ошибка валидации данных
 */
class DataValidationError : public DataLoaderException {
public:
    explicit DataValidationError(const std::string& msg) : DataLoaderException(msg) {}
};

/**
 * @brief Ошибка парсинга YAML
 */
class YamlParseError : public DataLoaderException {
public:
    explicit YamlParseError(const std::string& msg) : DataLoaderException(msg) {}
};

/**
 * @brief Ошибка парсинга CSV
 */
class CsvParseError : public DataLoaderException {
public:
    explicit CsvParseError(const std::string& msg) : DataLoaderException(msg) {}
};

// ==================== Структуры данных ====================

/**
 * @brief Конфигурация шага 1 (Инициализация)
 */
struct Step1Config {
    std::string clustering_method;  // "dbscan", "kmeans", "meanshift"
    float dbscan_eps = 0.5f;
    int dbscan_min_samples = 5;
    int kmeans_k = 5;
    float meanshift_bandwidth = 1.0f;
    std::string axes_method;  // "variance", "conditional_variance"
    int axes_bins = 10;
    bool axes_validation = true;
    float axes_validation_tolerance = 1e-6f;
    int random_seed = 42;  // seed для инициализации случайных чисел
    
    // Конфигурация препроцессинга (Шаг 1.1)
    bool enable_preprocessing = true;
    bool enable_validation = true;       // Валидация данных (1.1.1)
    bool enable_outlier_removal = true;  // Удаление выбросов (1.1.2)
    std::string outlier_method = "iqr"; // "iqr", "zscore", "lof"
    double outlier_multiplier = 1.5;     // Множитель IQR (по умолчанию 1.5)
    double zscore_threshold = 3.0;       // Порог Z-score
    int lof_k = 5;                       // Параметр K для LOF
    double lof_threshold = 1.5;           // Порог LOF
    bool strict_preprocessing = false;   // Strict mode для препроцессинга
};

/**
 * @brief Конфигурация шага 2 (Аппроксимация)
 */
struct Step2Config {
    float lambda = 1.0f;
    float mu = 1.0f;
    int max_attempts = 5;
    bool auto_select_type = true;
    int max_degree = 5;
    int max_rbf_centers = 50;
    float tolerance = 1e-3f;
    std::vector<std::string> approximation_types = {
        "POLY_RBF", "BSPLINE", "HIGH_DEG_POLY", "PURE_RBF"
    };
};

/**
 * @brief Конфигурация шага 3 (Пост-обработка)
 */
struct Step3Config {
    bool remove_parallel = true;
    bool merge_similar = true;
    float similarity_tolerance = 1e-4f;
    bool remove_sparse = true;
    int min_points = 3;
    bool check_consistency = true;
    float consistency_tolerance = 1e-3f;
};

/**
 * @brief Конфигурация шага 4 (Идентификация)
 */
struct Step4Config {
    bool strict_mode = false;
    float boundary_tolerance = 1e-6f;
    float k_blurred = 0.1f;
};

/**
 * @brief Конфигурация проверки k-размытости
 */
struct KBlurredCheckConfig {
    bool enabled = true;
    float k_value = 0.1f;
    bool quick_identification = true;
    std::string fail_action = "warn";  // "warn", "error", "ignore"
};

/**
 * @brief Пути к файлам ввода/вывода
 */
struct FilePaths {
    std::string points;
    std::string normals;           // может быть пустым
    std::string tolerance_zones;   // может быть пустым
    std::string metadata;          // может быть пустым
    std::string graph;
    std::string identification_api;
    std::string report;      // опционально
    std::string statistics;  // опционально
};

/**
 * @brief Полная конфигурация пайплайна
 */
struct PipelineConfig {
    // Общие параметры
    int n_dimensions = 3;
    int random_seed = 42;
    std::string checkpoint_dir = "./checkpoints";
    bool resume = false;
    ErrorHandlingPolicy error_policy = ErrorHandlingPolicy::TOLERANT;
    LogLevel log_level = LogLevel::INFO;

    // Настройки шагов
    Step1Config step1;
    Step2Config step2;
    Step3Config step3;
    Step4Config step4;
    KBlurredCheckConfig k_blurred_check;

    // Пути к файлам
    FilePaths input_files;
    FilePaths output_files;
};

/**
 * @brief Контрольная точка
 */
struct Point {
    int id;
    Eigen::VectorXd coordinates;  // размер: n_dimensions
    int cluster_id;
    double weight;

    Point() = default;
    Point(int id, const Eigen::VectorXd& coords, int cluster_id, double weight = 1.0)
        : id(id), coordinates(coords), cluster_id(cluster_id), weight(weight) {}
};

/**
 * @brief Облако контрольных точек
 */
struct PointCloud {
    int n_points = 0;
    int n_dimensions = 0;
    std::vector<Point> points;

    // Маппинг ID -> индекс для быстрого поиска
    std::unordered_map<int, int> id_to_index;

    // Получение матрицы координат (n_points × n_dimensions)
    Eigen::MatrixXd coordinates_matrix() const {
        Eigen::MatrixXd mat(n_points, n_dimensions);
        for (int i = 0; i < n_points; ++i) {
            mat.row(i) = points[i].coordinates;
        }
        return mat;
    }

    // Получение вектора cluster_id
    Eigen::VectorXi cluster_ids() const {
        Eigen::VectorXi ids(n_points);
        for (int i = 0; i < n_points; ++i) {
            ids[i] = points[i].cluster_id;
        }
        return ids;
    }

    // Получение вектора весов
    Eigen::VectorXd weights() const {
        Eigen::VectorXd w(n_points);
        for (int i = 0; i < n_points; ++i) {
            w[i] = points[i].weight;
        }
        return w;
    }
};

/**
 * @brief Облако нормалей
 */
struct NormalCloud {
    int n_points = 0;
    int n_dimensions = 0;
    std::vector<Eigen::VectorXd> normals;  // нормализованы
    std::vector<double> confidence;        // [0, 1], опционально

    NormalCloud() = default;

    NormalCloud(int n_points, int n_dimensions)
        : n_points(n_points), n_dimensions(n_dimensions) {
        normals.resize(n_points, Eigen::VectorXd::Zero(n_dimensions));
        confidence.assign(n_points, 1.0);
    }

    // Получение матрицы нормалей (n_points × n_dimensions)
    Eigen::MatrixXd normals_matrix() const {
        Eigen::MatrixXd mat(n_points, n_dimensions);
        for (int i = 0; i < n_points; ++i) {
            mat.row(i) = normals[i];
        }
        return mat;
    }
};

/**
 * @brief Зона погрешности для границы
 */
struct ToleranceZone {
    int boundary_id;
    int i;  // индекс области Θᵢ
    int j;  // индекс области Θⱼ
    double radius;
    std::optional<Eigen::VectorXd> center;  // размер: n_dimensions, опционально
};

/**
 * @brief Метаданные набора данных
 */
struct Metadata {
    std::string description;
    std::string source;
    int n_dimensions = 0;
    int n_points = 0;
    int n_clusters = 0;
    std::vector<std::string> axis_names;
    std::vector<std::string> units;
    nlohmann::json raw;  // полный JSON для совместимости

    Metadata() = default;
    explicit Metadata(const nlohmann::json& json) : raw(json) {
        description = json.value("description", "");
        source = json.value("source", "");
        n_dimensions = json.value("n_dimensions", 0);
        n_points = json.value("n_points", 0);
        n_clusters = json.value("n_clusters", 0);

        if (json.contains("coordinate_system")) {
            auto& cs = json["coordinate_system"];
            if (cs.contains("axis_names")) {
                axis_names = cs["axis_names"].get<std::vector<std::string>>();
            }
            if (cs.contains("units")) {
                units = cs["units"].get<std::vector<std::string>>();
            }
        }
    }
};

/**
 * @brief Статистика времени загрузки
 */
struct LoadingTiming {
    double config_load_time_ms = 0.0;
    double points_load_time_ms = 0.0;
    double normals_load_time_ms = 0.0;
    double tolerance_zones_load_time_ms = 0.0;
    double metadata_load_time_ms = 0.0;
    double validation_time_ms = 0.0;
    double total_time_ms = 0.0;
};

/**
 * @brief Результат загрузки всех данных
 */
struct LoadedData {
    PipelineConfig config;
    PointCloud points;
    std::optional<NormalCloud> normals;  // может отсутствовать
    std::vector<ToleranceZone> tolerance_zones;  // может быть пустым
    std::optional<Metadata> metadata;   // может отсутствовать
    LoadingTiming timing;
};
