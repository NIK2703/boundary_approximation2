#pragma once

#include <string>
#include <fstream>
#include <nlohmann/json.hpp>

#include "../utils/logger.hpp"
#include "types.hpp"

/**
 * @brief Парсер JSON метаданных
 */
class JsonParser {
public:
    /**
     * @brief Конструктор
     * @param file_path Путь к JSON файлу
     */
    explicit JsonParser(const std::string& file_path);

    /**
     * @brief Парсинг метаданных
     * @return Заполненная структура Metadata
     */
    Metadata parse();

    /**
     * @brief Получение сырого JSON объекта
     * Загружает файл при первом вызове, если ещё не загружен.
     */
    const nlohmann::json& raw_json();

private:
    std::string file_path_;
    nlohmann::json json_;
    bool loaded_ = false;

    /**
     * @brief Загрузка JSON файла
     */
    void load_file();

    /**
     * @brief Убедиться, что файл загружен
     */
    void ensure_loaded();
};
