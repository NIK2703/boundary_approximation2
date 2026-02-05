#include "data_loading/data_validator.hpp"
#include "data_loading/types.hpp"
#include "../utils/logger.hpp"

#include <algorithm>
#include <unordered_set>
#include <cmath>

std::vector<DataValidator::ValidationIssue> DataValidator::validate_all(
    const PipelineConfig& config,
    const PointCloud& points,
    const std::optional<NormalCloud>& normals,
    const std::vector<ToleranceZone>& tolerance_zones
) {
    Logger& logger = Logger::instance();
    logger.debug("=== Starting validation ===");
    std::vector<ValidationIssue> all_issues;

    auto add_issues = [&](const std::vector<ValidationIssue>& issues, const std::string& source) {
        logger.debug(source + ": returned " + std::to_string(issues.size()) + " issues");
        all_issues.insert(all_issues.end(), issues.begin(), issues.end());
    };

    add_issues(validate_config(config), "validate_config");
    add_issues(validate_points(config, points), "validate_points");
    if (normals) {
        add_issues(validate_normals(config, points, *normals), "validate_normals");
    }
    add_issues(validate_tolerance_zones(config, points, tolerance_zones), "validate_tolerance_zones");
    add_issues(validate_cross_references(points, normals), "validate_cross_references");

    // Логирование всех проблем
    int error_count = 0, warning_count = 0;
    for (const auto& issue : all_issues) {
        if (issue.severity == ValidationResult::ERROR) error_count++;
        else if (issue.severity == ValidationResult::WARNING) warning_count++;
    }

    logger.debug("Validation summary: " + std::to_string(error_count) +
                 " errors, " + std::to_string(warning_count) + " warnings");
    for (const auto& issue : all_issues) {
        std::string sev = (issue.severity == ValidationResult::ERROR) ? "ERROR" : "WARNING";
        logger.debug("  [" + sev + "] " + issue.message + " - " + issue.details);
    }

    logger.debug("=== Validation finished ===");
    return all_issues;
}

std::vector<DataValidator::ValidationIssue> DataValidator::validate_config(
    const PipelineConfig& config
) {
    std::vector<ValidationIssue> issues;

    // Проверка n_dimensions
    if (config.n_dimensions < 1 || config.n_dimensions > 20) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid n_dimensions",
            "Must be in [1, 20], got: " + std::to_string(config.n_dimensions)
        });
    }

    // Проверка step1
    if (config.step1.dbscan_eps <= 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid dbscan_eps",
            "Must be positive, got: " + std::to_string(config.step1.dbscan_eps)
        });
    }
    if (config.step1.dbscan_min_samples < 1) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid dbscan_min_samples",
            "Must be >= 1, got: " + std::to_string(config.step1.dbscan_min_samples)
        });
    }
    if (config.step1.kmeans_k < 1) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid kmeans_k",
            "Must be >= 1, got: " + std::to_string(config.step1.kmeans_k)
        });
    }
    if (config.step1.meanshift_bandwidth <= 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid meanshift_bandwidth",
            "Must be positive, got: " + std::to_string(config.step1.meanshift_bandwidth)
        });
    }
    if (config.step1.axes_bins < 1) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid axes_bins",
            "Must be >= 1, got: " + std::to_string(config.step1.axes_bins)
        });
    }

    // Проверка step2
    if (config.step2.lambda < 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid lambda",
            "Must be >= 0, got: " + std::to_string(config.step2.lambda)
        });
    }
    if (config.step2.mu < 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid mu",
            "Must be >= 0, got: " + std::to_string(config.step2.mu)
        });
    }
    if (config.step2.max_attempts < 1) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid max_attempts",
            "Must be >= 1, got: " + std::to_string(config.step2.max_attempts)
        });
    }
    if (config.step2.max_degree < 1) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid max_degree",
            "Must be >= 1, got: " + std::to_string(config.step2.max_degree)
        });
    }
    if (config.step2.max_rbf_centers < 1) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid max_rbf_centers",
            "Must be >= 1, got: " + std::to_string(config.step2.max_rbf_centers)
        });
    }
    if (config.step2.tolerance <= 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid tolerance",
            "Must be positive, got: " + std::to_string(config.step2.tolerance)
        });
    }

    // Проверка step3
    if (config.step3.min_points < 1) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid min_points",
            "Must be >= 1, got: " + std::to_string(config.step3.min_points)
        });
    }
    if (config.step3.similarity_tolerance <= 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid similarity_tolerance",
            "Must be positive, got: " + std::to_string(config.step3.similarity_tolerance)
        });
    }
    if (config.step3.consistency_tolerance <= 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid consistency_tolerance",
            "Must be positive, got: " + std::to_string(config.step3.consistency_tolerance)
        });
    }

    // Проверка step4
    if (config.step4.boundary_tolerance <= 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid boundary_tolerance",
            "Must be positive, got: " + std::to_string(config.step4.boundary_tolerance)
        });
    }
    if (config.step4.k_blurred <= 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid k_blurred",
            "Must be positive, got: " + std::to_string(config.step4.k_blurred)
        });
    }

    // Проверка k_blurred_check
    if (config.k_blurred_check.k_value <= 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "Invalid k_blurred_check.k_value",
            "Must be positive, got: " + std::to_string(config.k_blurred_check.k_value)
        });
    }

    // Проверка путей к файлам не требуется на этом этапе, 
    // так как данные уже загружены. Проверка наличия путей выполняется при парсинге конфига.

    return issues;
}

std::vector<DataValidator::ValidationIssue> DataValidator::validate_points(
    const PipelineConfig& config,
    const PointCloud& points
) {
    Logger& logger = Logger::instance();
    logger.debug("validate_points: n_points=" + std::to_string(points.n_points) +
                 ", n_dimensions=" + std::to_string(points.n_dimensions) +
                 ", config.n_dimensions=" + std::to_string(config.n_dimensions));
    std::vector<ValidationIssue> issues;

    // Проверка наличия точек
    if (points.n_points == 0) {
        issues.push_back({
            ValidationResult::ERROR,
            "No points loaded",
            "Point cloud is empty"
        });
        logger.debug("validate_points: ERROR - No points loaded");
        return issues;  // Дальнейшие проверки бессмысленны
    }

    // Проверка размерности
    if (points.n_dimensions != config.n_dimensions) {
        std::string msg = "Dimension mismatch";
        std::string details = "Config expects " + std::to_string(config.n_dimensions) +
                              " dimensions, points have " + std::to_string(points.n_dimensions);
        issues.push_back({ValidationResult::ERROR, msg, details});
        logger.debug("validate_points: " + msg + " - " + details);
    }

    // Проверка соответствия количества
    if (points.points.size() != static_cast<size_t>(points.n_points)) {
        issues.push_back({
            ValidationResult::ERROR,
            "Point count mismatch",
            "n_points=" + std::to_string(points.n_points) +
            " but actual vector size=" + std::to_string(points.points.size())
        });
    }

    // Проверка уникальности ID
    std::unordered_set<int> ids;
    for (const auto& point : points.points) {
        if (ids.count(point.id)) {
            issues.push_back({
                ValidationResult::ERROR,
                "Duplicate point ID",
                "Point id: " + std::to_string(point.id)
            });
        }
        ids.insert(point.id);
    }

    // Проверка координат
    for (const auto& point : points.points) {
        // Проверка размерности вектора координат
        if (point.coordinates.size() != static_cast<size_t>(config.n_dimensions)) {
            issues.push_back({
                ValidationResult::ERROR,
                "Point dimension mismatch",
                "Point id=" + std::to_string(point.id) +
                " has " + std::to_string(point.coordinates.size()) +
                " coordinates, expected " + std::to_string(config.n_dimensions)
            });
            continue;
        }

        // Проверка на NaN/Inf
        for (int d = 0; d < point.coordinates.size(); ++d) {
            double val = point.coordinates[d];
            if (std::isnan(val)) {
                issues.push_back({
                    ValidationResult::ERROR,
                    "NaN coordinate",
                    "Point id=" + std::to_string(point.id) +
                    ", dimension=" + std::to_string(d)
                });
            }
            if (std::isinf(val)) {
                issues.push_back({
                    ValidationResult::ERROR,
                    "Infinite coordinate",
                    "Point id=" + std::to_string(point.id) +
                    ", dimension=" + std::to_string(d)
                });
            }
        }

        // Проверка веса
        if (point.weight <= 0) {
            issues.push_back({
                ValidationResult::WARNING,
                "Invalid point weight",
                "Point id=" + std::to_string(point.id) +
                ", weight=" + std::to_string(point.weight) + " (should be > 0)"
            });
        }
    }

    // Проверка cluster_id
    std::unordered_map<int, int> cluster_counts;
    for (const auto& point : points.points) {
        cluster_counts[point.cluster_id]++;
    }

    // Подсчет количества неотрицательных кластеров
    int non_negative_clusters = 0;
    for (const auto& [cluster_id, _] : cluster_counts) {
        if (cluster_id >= 0) {
            non_negative_clusters++;
        }
    }

    // Проверяем размер кластеров только если есть ровно один неотрицательный кластер
    if (non_negative_clusters == 1) {
        for (const auto& [cluster_id, count] : cluster_counts) {
            if (cluster_id >= 0 && count < config.step3.min_points) {
                issues.push_back({
                    ValidationResult::WARNING,
                    "Cluster has too few points",
                    "Cluster " + std::to_string(cluster_id) +
                    " has " + std::to_string(count) +
                    " points (min required: " + std::to_string(config.step3.min_points) + ")"
                });
            }
        }
    }

    // Проверка маппинга id_to_index
    if (points.id_to_index.size() != points.points.size()) {
        issues.push_back({
            ValidationResult::WARNING,
            "ID to index mapping incomplete",
            "Map size: " + std::to_string(points.id_to_index.size()) +
            ", points size: " + std::to_string(points.points.size())
        });
    }

    return issues;
}

std::vector<DataValidator::ValidationIssue> DataValidator::validate_normals(
    const PipelineConfig& config,
    const PointCloud& points,
    const NormalCloud& normals
) {
    Logger& logger = Logger::instance();
    logger.debug("validate_normals: normals.n_points=" + std::to_string(normals.n_points) +
                 ", points.n_points=" + std::to_string(points.n_points) +
                 ", normals.n_dimensions=" + std::to_string(normals.n_dimensions));
    std::vector<ValidationIssue> issues;

    // Проверка количества
    if (normals.n_points != static_cast<int>(points.n_points)) {
        std::string msg = "Normals count mismatch";
        std::string details = "Points: " + std::to_string(points.n_points) +
                              ", normals: " + std::to_string(normals.n_points);
        issues.push_back({ValidationResult::ERROR, msg, details});
        logger.debug("validate_normals: " + msg + " - " + details);
        // Продолжаем проверки, не возвращаемся сразу
    }

    // Проверка размерности
    if (normals.n_dimensions != config.n_dimensions) {
        issues.push_back({
            ValidationResult::ERROR,
            "Normals dimension mismatch",
            "Config expects " + std::to_string(config.n_dimensions) +
            " dimensions, normals have " + std::to_string(normals.n_dimensions)
        });
    }

    // Проверка нормализации и корректности
    for (size_t i = 0; i < normals.normals.size(); ++i) {
        const auto& normal = normals.normals[i];

        // Проверка на NaN/Inf
        for (int d = 0; d < normal.size(); ++d) {
            if (std::isnan(normal[d])) {
                issues.push_back({
                    ValidationResult::ERROR,
                    "NaN in normal",
                    "Normal index=" + std::to_string(i) +
                    ", dimension=" + std::to_string(d)
                });
            }
            if (std::isinf(normal[d])) {
                issues.push_back({
                    ValidationResult::ERROR,
                    "Infinite value in normal",
                    "Normal index=" + std::to_string(i) +
                    ", dimension=" + std::to_string(d)
                });
            }
        }

        // Проверка нормализации
        double norm = normal.norm();
        if (norm < 1e-10) {
            issues.push_back({
                ValidationResult::ERROR,
                "Zero normal vector",
                "Normal index=" + std::to_string(i)
            });
        } else if (!is_normalized(normal, 1e-4)) {
            issues.push_back({
                ValidationResult::WARNING,
                "Normal not normalized",
                "Normal index=" + std::to_string(i) +
                ", norm=" + std::to_string(norm)
            });
        }

        // Проверка уверенности
        if (i < normals.confidence.size()) {
            double conf = normals.confidence[i];
            if (conf < 0 || conf > 1) {
                issues.push_back({
                    ValidationResult::WARNING,
                    "Invalid confidence value",
                    "Normal index=" + std::to_string(i) +
                    ", confidence=" + std::to_string(conf) + " (should be in [0, 1])"
                });
            }
        }
    }

    return issues;
}

std::vector<DataValidator::ValidationIssue> DataValidator::validate_tolerance_zones(
    const PipelineConfig& config,
    const PointCloud& points,
    const std::vector<ToleranceZone>& zones
) {
    Logger& logger = Logger::instance();
    logger.debug("validate_tolerance_zones: zones count=" + std::to_string(zones.size()));
    std::vector<ValidationIssue> issues;

    if (zones.empty()) {
        logger.debug("validate_tolerance_zones: no zones, returning");
        return issues;
    }

    // Сбор всех cluster_id
    std::unordered_set<int> cluster_ids;
    for (const auto& point : points.points) {
        if (point.cluster_id >= 0) {
            cluster_ids.insert(point.cluster_id);
        }
    }

    // Проверка уникальности boundary_id
    std::unordered_set<int> boundary_ids;
    for (const auto& zone : zones) {
        if (boundary_ids.count(zone.boundary_id)) {
            issues.push_back({
                ValidationResult::ERROR,
                "Duplicate boundary_id",
                "boundary_id=" + std::to_string(zone.boundary_id)
            });
        }
        boundary_ids.insert(zone.boundary_id);

        // Проверка индексов кластеров
        if (zone.i < -1 || zone.i >= 1000) {  // грубая проверка
            issues.push_back({
                ValidationResult::WARNING,
                "Suspicious cluster index i",
                "boundary_id=" + std::to_string(zone.boundary_id) +
                ", i=" + std::to_string(zone.i)
            });
        }
        if (zone.j < -1 || zone.j >= 1000) {
            issues.push_back({
                ValidationResult::WARNING,
                "Suspicious cluster index j",
                "boundary_id=" + std::to_string(zone.boundary_id) +
                ", j=" + std::to_string(zone.j)
            });
        }

        // Проверка существования кластеров (если не -1)
        if (zone.i >= 0 && cluster_ids.count(zone.i) == 0) {
            issues.push_back({
                ValidationResult::ERROR,
                "Cluster index i does not exist",
                "boundary_id=" + std::to_string(zone.boundary_id) +
                ", i=" + std::to_string(zone.i)
            });
        }
        if (zone.j >= 0 && cluster_ids.count(zone.j) == 0) {
            issues.push_back({
                ValidationResult::ERROR,
                "Cluster index j does not exist",
                "boundary_id=" + std::to_string(zone.boundary_id) +
                ", j=" + std::to_string(zone.j)
            });
        }

        // Проверка радиуса
        if (zone.radius <= 0) {
            issues.push_back({
                ValidationResult::ERROR,
                "Invalid radius",
                "boundary_id=" + std::to_string(zone.boundary_id) +
                ", radius=" + std::to_string(zone.radius) + " (must be positive)"
            });
        } else if (zone.radius > 1e6) {
            issues.push_back({
                ValidationResult::WARNING,
                "Suspiciously large radius",
                "boundary_id=" + std::to_string(zone.boundary_id) +
                ", radius=" + std::to_string(zone.radius)
            });
        }

        // Проверка центра, если задан
        if (zone.center) {
            for (int d = 0; d < zone.center->size(); ++d) {
                double val = (*zone.center)[d];
                if (std::isnan(val)) {
                    issues.push_back({
                        ValidationResult::ERROR,
                        "NaN in tolerance zone center",
                        "boundary_id=" + std::to_string(zone.boundary_id) +
                        ", dimension=" + std::to_string(d)
                    });
                }
                if (std::isinf(val)) {
                    issues.push_back({
                        ValidationResult::ERROR,
                        "Infinite value in tolerance zone center",
                        "boundary_id=" + std::to_string(zone.boundary_id) +
                        ", dimension=" + std::to_string(d)
                    });
                }
            }
        }
    }

    return issues;
}

std::vector<DataValidator::ValidationIssue> DataValidator::validate_cross_references(
    const PointCloud& points,
    const std::optional<NormalCloud>& normals
) {
    std::vector<ValidationIssue> issues;

    if (!normals) {
        return issues;
    }

    // Проверка, что все точки имеют нормали
    // (проверяется в load_normals через id_to_index)

    return issues;
}

bool DataValidator::is_valid_cluster_id(int cluster_id) {
    // cluster_id может быть -1 (выброс) или >=0
    return cluster_id >= -1;
}

bool DataValidator::is_normalized(const Eigen::VectorXd& v, double tolerance) {
    double norm = v.norm();
    return std::abs(norm - 1.0) < tolerance;
}

std::vector<DataValidator::ValidationIssue> DataValidator::validate_bounding_box(
    const PointCloud& points,
    const Eigen::VectorXd& min_bound,
    const Eigen::VectorXd& max_bound,
    const DataValidatorConfig& config
) {
    std::vector<ValidationIssue> issues;
    
    // Проверка размерностей
    if (min_bound.size() != max_bound.size()) {
        issues.push_back({
            ValidationResult::ERROR,
            "Bounding box dimension mismatch",
            "min_bound and max_bound have different dimensions"
        });
        return issues;
    }
    
    if (points.n_dimensions != min_bound.size()) {
        issues.push_back({
            ValidationResult::ERROR,
            "Bounding box dimension mismatch with points",
            "Points have " + std::to_string(points.n_dimensions) + 
            " dimensions, bounding box has " + std::to_string(min_bound.size())
        });
        return issues;
    }
    
    // Проверка, что min_bound <= max_bound
    for (int d = 0; d < min_bound.size(); ++d) {
        if (min_bound[d] > max_bound[d]) {
            issues.push_back({
                ValidationResult::ERROR,
                "Invalid bounding box",
                "min_bound[" + std::to_string(d) + "]=" + std::to_string(min_bound[d]) + 
                " > max_bound[" + std::to_string(d) + "]=" + std::to_string(max_bound[d])
            });
        }
    }
    
    // Проверка каждой точки
    for (const auto& point : points.points) {
        for (int d = 0; d < point.coordinates.size(); ++d) {
            double coord = point.coordinates[d];
            if (coord < min_bound[d] || coord > max_bound[d]) {
                issues.push_back({
                    ValidationResult::WARNING,
                    "Point outside bounding box",
                    "Point id=" + std::to_string(point.id) + 
                    " has coordinate[" + std::to_string(d) + "]=" + std::to_string(coord) + 
                    " outside [" + std::to_string(min_bound[d]) + ", " + 
                    std::to_string(max_bound[d]) + "]"
                });
                break;  // Один issue на точку достаточно
            }
        }
    }
    
    return issues;
}
