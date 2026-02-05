#include "data_loading/json_parser.hpp"
#include <fstream>
#include <stdexcept>

JsonParser::JsonParser(const std::string& file_path)
    : file_path_(file_path), json_(), loaded_(false) {
}

Metadata JsonParser::parse() {
    Logger& logger = Logger::instance();
    logger.debug("Parsing JSON metadata from: " + file_path_);

    // Убедимся, что файл загружен
    ensure_loaded();

    try {
        Metadata metadata(json_);

        logger.info("Metadata parsed: " + metadata.description);
        return metadata;

    } catch (const std::exception& e) {
        logger.error("Failed to parse JSON metadata: " + std::string(e.what()));
        throw;
    }
}

const nlohmann::json& JsonParser::raw_json() {
    Logger& logger = Logger::instance();
    logger.debug("Accessing raw JSON from: " + file_path_);

    ensure_loaded();
    return json_;
}

void JsonParser::ensure_loaded() {
    if (loaded_) {
        return;
    }
    load_file();
    loaded_ = true;
}

void JsonParser::load_file() {
    Logger& logger = Logger::instance();

    try {
        std::ifstream file(file_path_);
        if (!file.is_open()) {
            throw FileNotFoundError(file_path_);
        }

        file >> json_;

        logger.debug("JSON file loaded: " + file_path_);

    } catch (const nlohmann::json::parse_error& e) {
        throw DataFormatError("JSON parse error in '" + file_path_ + "': " + e.what());
    } catch (const std::exception& e) {
        logger.error("Failed to load JSON file: " + file_path_ + " - " + e.what());
        throw;
    }
}
