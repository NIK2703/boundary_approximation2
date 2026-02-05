#include "data_loading/input_data_loader.hpp"
#include "data_loading/config_parser.hpp"
#include "data_loading/csv_parser.hpp"
#include "data_loading/json_parser.hpp"
#include "data_loading/data_validator.hpp"

#include <fstream>
#include <stdexcept>

InputDataLoader::InputDataLoader(
    const std::string& config_path,
    ErrorHandlingPolicy error_policy,
    LogLevel log_level
)
    : config_path_(config_path)
    , error_policy_(error_policy)
    , log_level_(log_level)
{
    // Инициализация логгера (conversion from LogLevel to Logger::Level)
    Logger::instance().set_level(static_cast<Logger::Level>(log_level));
}

LoadedData InputDataLoader::load() {
    Logger& logger = Logger::instance();
    logger.info("Starting data loading from: " + config_path_);
    timer_.reset();

    try {
        // 1. Загрузка конфигурации
        logger.debug("Loading configuration...");
        auto config_start = timer_.now();
        load_config();
        data_.timing.config_load_time_ms = timer_.elapsed_ms();
        logger.info("Configuration loaded: n_dimensions=" +
                    std::to_string(data_.config.n_dimensions));

        // 2. Загрузка точек
        logger.debug("Loading points...");
        auto points_start = timer_.now();
        load_points();
        data_.timing.points_load_time_ms = timer_.elapsed_ms() - data_.timing.config_load_time_ms;
        logger.info("Loaded " + std::to_string(data_.points.n_points) + " points");

        // 3. Загрузка нормалей (опционально)
        if (!data_.config.input_files.normals.empty()) {
            logger.debug("Loading normals...");
            auto normals_start = timer_.now();
            load_normals();
            data_.timing.normals_load_time_ms = timer_.elapsed_ms() - data_.timing.points_load_time_ms - data_.timing.config_load_time_ms;
            if (data_.normals) {
                logger.info("Loaded normals for " +
                            std::to_string(data_.normals->n_points) + " points");
            }
        } else {
            logger.info("Normals file not specified, skipping");
            data_.timing.normals_load_time_ms = 0.0;
        }

        // 4. Загрузка tolerance_zones (опционально)
        if (!data_.config.input_files.tolerance_zones.empty()) {
            logger.debug("Loading tolerance zones...");
            auto tol_start = timer_.now();
            load_tolerance_zones();
            data_.timing.tolerance_zones_load_time_ms = timer_.elapsed_ms() -
                (data_.timing.points_load_time_ms + data_.timing.config_load_time_ms +
                 data_.timing.normals_load_time_ms);
            logger.info("Loaded " + std::to_string(data_.tolerance_zones.size()) +
                        " tolerance zones");
        } else {
            logger.info("Tolerance zones file not specified, skipping");
            data_.timing.tolerance_zones_load_time_ms = 0.0;
        }

        // 5. Загрузка metadata (опционально)
        if (!data_.config.input_files.metadata.empty()) {
            logger.debug("Loading metadata...");
            auto meta_start = timer_.now();
            load_metadata();
            data_.timing.metadata_load_time_ms = timer_.elapsed_ms() -
                (data_.timing.points_load_time_ms + data_.timing.config_load_time_ms +
                 data_.timing.normals_load_time_ms + data_.timing.tolerance_zones_load_time_ms);
            if (data_.metadata) {
                logger.info("Metadata loaded: " + data_.metadata->description);
            }
        } else {
            logger.info("Metadata file not specified, skipping");
            data_.timing.metadata_load_time_ms = 0.0;
        }

        // 6. Валидация
        logger.debug("Validating loaded data...");
        double validation_start = timer_.elapsed_ms();  // запоминаем текущее кумулятивное время
        validate();
        data_.timing.validation_time_ms = timer_.elapsed_ms() - validation_start;
        logger.info("Validation complete: " +
                    std::to_string(validation_issues_.size()) + " issues found");

        // 7. Обработка ошибок валидации согласно политике
        handle_validation_errors();

        // 8. Итоговая статистика
        data_.timing.total_time_ms = timer_.elapsed_ms();
        logger.info("Data loading completed in " +
                    std::to_string(data_.timing.total_time_ms) + " ms");

        return data_;

    } catch (const std::exception& e) {
        logger.error("Data loading failed: " + std::string(e.what()));
        throw;  // Пробрасываем исключение дальше
    }
}

void InputDataLoader::load_config() {
    ConfigParser parser(config_path_);
    data_.config = parser.parse();
}

void InputDataLoader::load_points() {
    Logger& logger = Logger::instance();
    logger.debug("=== Starting load_points() ===");

    try {
        logger.debug("Loading CSV from: " + data_.config.input_files.points);
        CsvParser parser(data_.config.input_files.points);
        const auto& data = parser.read_all();

        logger.debug("CSV loaded, rows: " + std::to_string(data.size()) +
                     ", columns: " + std::to_string(parser.header().size()));

        // Проверка обязательных колонок: id и cluster_id
        logger.debug("Checking required columns: id, cluster_id");
        if (!parser.has_column("id")) {
            logger.error("Missing required column: id");
            throw DataFormatError("Missing required column in points.csv: id");
        }
        if (!parser.has_column("cluster_id")) {
            logger.error("Missing required column: cluster_id");
            throw DataFormatError("Missing required column in points.csv: cluster_id");
        }

        // Определение количества доступных координатных колонок (x1, x2, ...) - они должны быть идти подряд с x1
        int max_available = 0;
        while (true) {
            int i = max_available + 1;
            std::string col_name = "x" + std::to_string(i);
            if (parser.has_column(col_name)) {
                max_available = i;
            } else {
                break;
            }
        }
        logger.debug("Available coordinate columns (x1..x" + std::to_string(max_available) + ")");
        if (max_available == 0) {
            throw DataFormatError("Missing required coordinate columns in points.csv (expected x1, x2, ...)");
        }

        // Определяем, сколько измерений загружать:
        int load_dims = (data_.config.n_dimensions <= max_available) ? data_.config.n_dimensions : max_available;
        logger.debug("Config n_dimensions: " + std::to_string(data_.config.n_dimensions) +
                     ", will load " + std::to_string(load_dims) + " dimensions");

        // Загрузка данных
        PointCloud& cloud = data_.points;
        cloud.n_dimensions = load_dims;
        cloud.n_points = static_cast<int>(data.size());
        cloud.points.reserve(cloud.n_points);
        cloud.id_to_index.reserve(cloud.n_points);

        // Индексы колонок
        int id_idx = parser.column_index("id");
        int cluster_id_idx = parser.column_index("cluster_id");
        std::vector<int> coord_indices;
        for (int i = 1; i <= load_dims; ++i) {
            int idx = parser.column_index("x" + std::to_string(i));
            coord_indices.push_back(idx);
            logger.debug("Coordinate x" + std::to_string(i) + " at column index " + std::to_string(idx));
        }
        int weight_idx = -1;
        if (parser.has_column("weight")) {
            weight_idx = parser.column_index("weight");
            logger.debug("Weight column found at index " + std::to_string(weight_idx));
        } else {
            logger.debug("No weight column, using default 1.0");
        }

        // Чтение точек
        int duplicate_id = -1;
        for (size_t row = 0; row < data.size(); ++row) {
            int point_id = CsvParser::convert_string<int>(data[row][id_idx]);
            Eigen::VectorXd coords(load_dims);
            for (int d = 0; d < load_dims; ++d) {
                coords[d] = CsvParser::convert_string<double>(data[row][coord_indices[d]]);
            }
            int cluster_id = CsvParser::convert_string<int>(data[row][cluster_id_idx]);
            double weight = weight_idx >= 0 ?
                CsvParser::convert_string<double>(data[row][weight_idx]) : 1.0;

            // Проверка уникальности ID
            if (cloud.id_to_index.find(point_id) != cloud.id_to_index.end()) {
                duplicate_id = point_id;
                throw DataFormatError("Duplicate point id: " + std::to_string(point_id));
            }

            cloud.id_to_index[point_id] = static_cast<int>(cloud.points.size());
            cloud.points.emplace_back(point_id, coords, cluster_id, weight);
        }

        logger.debug("Loaded points: " + std::to_string(cloud.n_points) + " points, " +
                    std::to_string(cloud.n_dimensions) + " dimensions");

    } catch (const std::exception& e) {
        logger.error("Failed to load points: " + std::string(e.what()));
        throw;
    }
    logger.debug("=== Finished load_points() ===");
}

void InputDataLoader::load_normals() {
    Logger& logger = Logger::instance();

    try {
        CsvParser parser(data_.config.input_files.normals);
        const auto& data = parser.read_all();

        // Определение фактического количества нормальных колонок (nx, ny, nz, n4, ...)
        std::vector<std::string> normal_col_names;
        int actual_normal_dims = 0;
        while (true) {
            std::string col_name;
            if (actual_normal_dims == 0) col_name = "nx";
            else if (actual_normal_dims == 1) col_name = "ny";
            else if (actual_normal_dims == 2) col_name = "nz";
            else col_name = "n" + std::to_string(actual_normal_dims + 1);
            if (parser.has_column(col_name)) {
                normal_col_names.push_back(col_name);
                actual_normal_dims++;
            } else {
                break;
            }
        }
        if (actual_normal_dims == 0) {
            throw DataFormatError("Missing normal columns in normals.csv (expected at least nx)");
        }

        NormalCloud& cloud = data_.normals.emplace();
        cloud.n_points = data_.points.n_points;
        cloud.n_dimensions = actual_normal_dims;
        cloud.normals.resize(cloud.n_points);
        cloud.confidence.resize(cloud.n_points, 1.0);

        // Индексы колонок
        int point_id_idx = parser.column_index("point_id");
        std::vector<int> normal_indices;
        for (const auto& col_name : normal_col_names) {
            normal_indices.push_back(parser.column_index(col_name));
        }
        int confidence_idx = parser.has_column("confidence") ?
            parser.column_index("confidence") : -1;

        // Чтение нормалей
        for (size_t row = 0; row < data.size(); ++row) {
            int point_id = CsvParser::convert_string<int>(data[row][point_id_idx]);

            // Проверка существования точки
            if (data_.points.id_to_index.find(point_id) == data_.points.id_to_index.end()) {
                throw DataFormatError("Normal references non-existent point id: " +
                                      std::to_string(point_id));
            }

            int point_idx = data_.points.id_to_index.at(point_id);
            Eigen::VectorXd normal(actual_normal_dims);
            for (int d = 0; d < actual_normal_dims; ++d) {
                normal[d] = CsvParser::convert_string<double>(data[row][normal_indices[d]]);
            }

            // Проверка нормализации
            double norm = normal.norm();
            if (norm < 1e-10) {
                throw DataFormatError("Zero normal vector for point_id: " +
                                      std::to_string(point_id));
            }

            if (std::abs(norm - 1.0) > 1e-4) {
                if (data_.config.error_policy == ErrorHandlingPolicy::STRICT) {
                    throw DataFormatError("Normal not normalized: point_id=" +
                                          std::to_string(point_id) + ", norm=" +
                                          std::to_string(norm));
                } else {
                    // Нормализовать автоматически (tolerant режим)
                    normal /= norm;
                    logger.warn("Auto-normalized normal for point_id=" +
                                std::to_string(point_id));
                }
            }

            cloud.normals[point_idx] = normal;

            if (confidence_idx >= 0) {
                cloud.confidence[point_idx] = CsvParser::convert_string<double>(
                    data[row][confidence_idx]
                );
            }
        }

    } catch (const std::exception& e) {
        logger.error("Failed to load normals: " + std::string(e.what()));
        throw;
    }
}

void InputDataLoader::load_tolerance_zones() {
    Logger& logger = Logger::instance();

    try {
        CsvParser parser(data_.config.input_files.tolerance_zones);
        const auto& data = parser.read_all();

        // Проверка обязательных колонок
        std::vector<std::string> required = {
            "boundary_id", "i", "j", "radius"
        };
        for (const auto& col : required) {
            if (!parser.has_column(col)) {
                throw DataFormatError("Missing required column in tolerance_zones.csv: " + col);
            }
        }

        std::vector<ToleranceZone>& zones = data_.tolerance_zones;
        zones.reserve(data.size());

        // Индексы колонок
        int boundary_id_idx = parser.column_index("boundary_id");
        int i_idx = parser.column_index("i");
        int j_idx = parser.column_index("j");
        int radius_idx = parser.column_index("radius");

        // Проверка наличия колонок центра
        bool has_center = true;
        std::vector<int> center_indices;
        for (int d = 0; d < data_.config.n_dimensions; ++d) {
            std::string col = "center_x" + std::to_string(d + 1);
            if (!parser.has_column(col)) {
                has_center = false;
                break;
            }
            center_indices.push_back(parser.column_index(col));
        }

        // Чтение зон
        for (size_t row = 0; row < data.size(); ++row) {
            ToleranceZone zone;
            zone.boundary_id = CsvParser::convert_string<int>(data[row][boundary_id_idx]);
            zone.i = CsvParser::convert_string<int>(data[row][i_idx]);
            zone.j = CsvParser::convert_string<int>(data[row][j_idx]);
            zone.radius = CsvParser::convert_string<double>(data[row][radius_idx]);

            if (zone.radius <= 0) {
                throw DataFormatError("Invalid radius for boundary_id=" +
                                      std::to_string(zone.boundary_id) + ": " +
                                      std::to_string(zone.radius));
            }

            if (has_center) {
                Eigen::VectorXd center(data_.config.n_dimensions);
                for (int d = 0; d < data_.config.n_dimensions; ++d) {
                    center[d] = CsvParser::convert_string<double>(data[row][center_indices[d]]);
                }
                zone.center = center;
            } else {
                zone.center = std::nullopt;
            }

            zones.push_back(std::move(zone));
        }

    } catch (const std::exception& e) {
        logger.error("Failed to load tolerance zones: " + std::string(e.what()));
        throw;
    }
}

void InputDataLoader::load_metadata() {
    Logger& logger = Logger::instance();

    try {
        JsonParser parser(data_.config.input_files.metadata);
        data_.metadata = parser.parse();
    } catch (const std::exception& e) {
        logger.error("Failed to load metadata: " + std::string(e.what()));
        throw;
    }
}

void InputDataLoader::validate() {
    Logger& logger = Logger::instance();

    validation_issues_ = DataValidator::validate_all(
        data_.config,
        data_.points,
        data_.normals,
        data_.tolerance_zones
    );

    // Логирование проблем
    for (const auto& issue : validation_issues_) {
        std::string severity_str;
        switch (issue.severity) {
            case DataValidator::ValidationResult::ERROR: severity_str = "ERROR"; break;
            case DataValidator::ValidationResult::WARNING: severity_str = "WARNING"; break;
            case DataValidator::ValidationResult::VALID: severity_str = "VALID"; break;
        }
        logger.log(
            static_cast<Logger::Level>(
                issue.severity == DataValidator::ValidationResult::ERROR ? static_cast<int>(Logger::Level::ERROR) :
                issue.severity == DataValidator::ValidationResult::WARNING ? static_cast<int>(Logger::Level::WARN) :
                static_cast<int>(Logger::Level::INFO)
            ),
            "[" + severity_str + "] " + issue.message + ": " + issue.details
        );
    }
}

void InputDataLoader::handle_validation_errors() {
    if (validation_issues_.empty()) {
        return;
    }

    bool has_errors = false;
    for (const auto& issue : validation_issues_) {
        if (issue.severity == DataValidator::ValidationResult::ERROR) {
            has_errors = true;
            break;
        }
    }

    if (has_errors) {
        switch (error_policy_) {
            case ErrorHandlingPolicy::STRICT:
                throw DataValidationError(
                    "Validation failed with " + std::to_string(
                        std::count_if(validation_issues_.begin(), validation_issues_.end(),
                            [](const auto& i) { return i.severity == DataValidator::ValidationResult::ERROR; }
                        )
                    ) + " errors"
                );
            case ErrorHandlingPolicy::TOLERANT:
                Logger::instance().warn("Continuing despite validation errors (tolerant mode)");
                break;
            case ErrorHandlingPolicy::SKIP_INVALID:
                Logger::instance().warn("SKIP_INVALID mode not fully implemented yet");
                break;
        }
    }
}
