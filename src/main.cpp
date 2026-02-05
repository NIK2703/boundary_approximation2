#include <iostream>
#include <string>
#include <vector>

#include "data_loading/input_data_loader.hpp"
#include "utils/logger.hpp"
#include "step1/step1_pipeline.hpp"

void print_usage(const char* prog_name) {
    std::cout << "Usage: " << prog_name << " <config.yaml> [OPTIONS]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --output <path>        Output directory for results (default: output/)\n";
    std::cout << "  --log-level <level>   Log level: debug, info, warn, error (default: info)\n";
    std::cout << "  --error-policy <pol>  Error policy: strict, tolerant, skip_invalid (default: tolerant)\n";
    std::cout << "  --help                Show this help message\n";
}

int main(int argc, char* argv[]) {
    try {
        // Парсинг аргументов командной строки
        if (argc < 2) {
            print_usage(argv[0]);
            return 1;
        }

        std::string config_path = argv[1];
        std::string output_path = "output/";
        LogLevel log_level = LogLevel::INFO;
        ErrorHandlingPolicy error_policy = ErrorHandlingPolicy::TOLERANT;

        // Парсинг опций
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            } else if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else if (arg == "--log-level" && i + 1 < argc) {
                std::string level = argv[++i];
                if (level == "debug") log_level = LogLevel::DEBUG;
                else if (level == "info") log_level = LogLevel::INFO;
                else if (level == "warn" || level == "warning") log_level = LogLevel::WARN;
                else if (level == "error") log_level = LogLevel::ERROR;
                else {
                    std::cerr << "Invalid log level: " << level << "\n";
                    return 1;
                }
            } else if (arg == "--error-policy" && i + 1 < argc) {
                std::string policy = argv[++i];
                if (policy == "strict") error_policy = ErrorHandlingPolicy::STRICT;
                else if (policy == "tolerant") error_policy = ErrorHandlingPolicy::TOLERANT;
                else if (policy == "skip_invalid") error_policy = ErrorHandlingPolicy::SKIP_INVALID;
                else {
                    std::cerr << "Invalid error policy: " << policy << "\n";
                    return 1;
                }
            } else {
                std::cerr << "Unknown option: " << arg << "\n";
                return 1;
            }
        }

        // Настройка логгера (conversion from LogLevel to Logger::Level)
        Logger::instance().set_level(static_cast<Logger::Level>(log_level));

        std::cout << "\n=== Mixed Approximation Data Loader ===\n\n";

        // Загрузка данных
        InputDataLoader loader(config_path, error_policy, log_level);

        try {
            LoadedData data = loader.load();

            // Вывод сводки
            std::cout << "\n=== Loading Summary ===\n";
            std::cout << "Configuration:\n";
            std::cout << "  Dimensions: " << data.config.n_dimensions << "\n";
            std::cout << "  Clustering method: " << data.config.step1.clustering_method << "\n";
            std::cout << "  Axes method: " << data.config.step1.axes_method << "\n\n";

            std::cout << "Points:\n";
            std::cout << "  Total: " << data.points.n_points << "\n";
            std::cout << "  Dimensions: " << data.points.n_dimensions << "\n";

            // Подсчёт кластеров
            std::unordered_map<int, int> cluster_counts;
            for (const auto& p : data.points.points) {
                cluster_counts[p.cluster_id]++;
            }
            std::cout << "  Clusters: " << cluster_counts.size() << "\n";
            for (const auto& [cluster_id, count] : cluster_counts) {
                std::cout << "    Cluster " << cluster_id << ": " << count << " points\n";
            }

            std::cout << "\nNormals: ";
            if (data.normals) {
                std::cout << "YES (" << data.normals->n_points << " vectors)\n";
            } else {
                std::cout << "NO\n";
            }

            std::cout << "\nTolerance Zones: " << data.tolerance_zones.size() << "\n";
            for (const auto& zone : data.tolerance_zones) {
                std::cout << "  Boundary " << zone.boundary_id
                          << ": Θ" << zone.i << " ↔ Θ" << zone.j
                          << ", radius=" << zone.radius;
                if (zone.center) {
                    std::cout << ", center=(";
                    for (int d = 0; d < zone.center->size(); ++d) {
                        if (d > 0) std::cout << ", ";
                        std::cout << (*zone.center)[d];
                    }
                    std::cout << ")";
                }
                std::cout << "\n";
            }

            std::cout << "\nMetadata: ";
            if (data.metadata) {
                std::cout << "YES\n";
                std::cout << "  Description: " << data.metadata->description << "\n";
                std::cout << "  Source: " << data.metadata->source << "\n";
                std::cout << "  Points: " << data.metadata->n_points << "\n";
                std::cout << "  Clusters: " << data.metadata->n_clusters << "\n";
            } else {
                std::cout << "NO\n";
            }

            std::cout << "\nTiming (ms):\n";
            std::cout << "  Config: " << data.timing.config_load_time_ms << "\n";
            std::cout << "  Points: " << data.timing.points_load_time_ms << "\n";
            std::cout << "  Normals: " << data.timing.normals_load_time_ms << "\n";
            std::cout << "  Tolerance zones: " << data.timing.tolerance_zones_load_time_ms << "\n";
            std::cout << "  Metadata: " << data.timing.metadata_load_time_ms << "\n";
            std::cout << "  Validation: " << data.timing.validation_time_ms << "\n";
            std::cout << "  Total: " << data.timing.total_time_ms << "\n";

            std::cout << "\nValidation:\n";
            std::cout << "  Valid: " << (loader.is_valid() ? "YES" : "NO") << "\n";
            std::cout << "  Issues: " << loader.validation_issues().size() << "\n";
            for (const auto& issue : loader.validation_issues()) {
                std::string severity = "UNKNOWN";
                switch (issue.severity) {
                    case DataValidator::ValidationResult::ERROR: severity = "ERROR"; break;
                    case DataValidator::ValidationResult::WARNING: severity = "WARNING"; break;
                    case DataValidator::ValidationResult::VALID: severity = "VALID"; break;
                }
                std::cout << "    [" << severity << "] " << issue.message << "\n";
                if (!issue.details.empty()) {
                    std::cout << "      " << issue.details << "\n";
                }
            }

            std::cout << "\nData loaded successfully!\n";
            std::cout << "==========================================\n\n";

            // ==================== ШАГ 1: ИНИЦИАЛИЗАЦИЯ ====================
            std::cout << "=== Step 1: Initialization (Hierarchy Building) ===\n\n";

            try {
                // Создание пайплайна Шага 1
                step1::Step1Pipeline step1(data.config.step1);

                // Запуск построения иерархии
                auto step1_result = step1.run(data.points, data.normals);

                if (!step1_result.success) {
                    std::cerr << "Step 1 FAILED: " << step1_result.error_message << "\n";
                    if (error_policy == ErrorHandlingPolicy::STRICT) {
                        return 1;
                    }
                } else {
                    std::cout << "\nStep 1 completed successfully!\n";
                    std::cout << "  Total nodes: " << step1_result.statistics.total_nodes << "\n";
                    std::cout << "  Levels: " << step1_result.statistics.max_level << "\n";
                    std::cout << "  Time: " << step1_result.total_time_ms << " ms\n\n";

                    // Вывод детальной статистики по уровням
                    for (size_t i = 0; i < step1_result.statistics.nodes_per_level.size(); ++i) {
                        int level = i + 1;
                        std::cout << "  Level " << level << ": "
                                  << step1_result.statistics.nodes_per_level[i] << " nodes, "
                                  << step1_result.statistics.points_per_level[i] << " points\n";
                    }
                    std::cout << "\n";
                }

            } catch (const std::exception& e) {
                std::cerr << "Step 1 exception: " << e.what() << "\n";
                if (error_policy == ErrorHandlingPolicy::STRICT) {
                    return 1;
                }
            }

            std::cout << "\nAll steps completed!\n";
            return 0;

        } catch (const DataValidationError& e) {
            std::cerr << "\nValidation failed: " << e.what() << "\n";
            std::cerr << "Check the log for details.\n";
            return 1;
        } catch (const DataLoaderException& e) {
            std::cerr << "\nLoading failed: " << e.what() << "\n";
            return 1;
        }

    } catch (const std::exception& e) {
        std::cerr << "\nUnexpected error: " << e.what() << std::endl;
        return 1;
    }
}
