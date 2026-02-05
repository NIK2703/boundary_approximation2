#pragma once

#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <stdexcept>
#include <unordered_map>

#include "../utils/logger.hpp"

/**
 * @brief Парсер CSV файлов
 */
class CsvParser {
public:
    struct Options {
        char delimiter = ',';           // Разделитель колонок
        bool has_header = true;         // Есть ли заголовок
        std::string comment_char = "#"; // Символ комментария
        bool trim_whitespace = true;    // Обрезать пробелы
    };

    /**
     * @brief Конструктор с опциями
     */
    explicit CsvParser(const std::string& file_path, Options options)
        : file_path_(file_path), options_(options) {
        load_file();
    }

    /**
     * @brief Конструктор с опциями по умолчанию
     */
    explicit CsvParser(const std::string& file_path)
        : CsvParser(file_path, Options{}) {}

    /**
     * @brief Получение всех данных
     * @return Вектор строк, каждая строка - вектор полей
     */
    const std::vector<std::vector<std::string>>& read_all() const {
        return data_;
    }

    /**
     * @brief Получение заголовка
     */
    const std::vector<std::string>& header() const {
        return header_;
    }

    /**
     * @brief Проверка существования колонки
     */
    bool has_column(const std::string& column_name) const {
        if (!options_.has_header) {
            throw std::invalid_argument("Cannot check column existence without header");
        }
        return column_index_map_.find(column_name) != column_index_map_.end();
    }

    /**
     * @brief Получение индекса колонки по имени
     * @throws std::out_of_range если колонка не найдена
     */
    int column_index(const std::string& column_name) const {
        if (!options_.has_header) {
            throw std::invalid_argument("Cannot get column index without header");
        }
        auto it = column_index_map_.find(column_name);
        if (it == column_index_map_.end()) {
            throw std::out_of_range("Column not found: " + column_name);
        }
        return it->second;
    }

    /**
     * @brief Получение списка имён колонок
     */
    std::vector<std::string> column_names() const {
        return header_;
    }

    /**
     * @brief Получение числа строк данных
     */
    size_t row_count() const {
        return data_.size();
    }

    /**
     * @brief Получение значения в конкретной ячейке
     * @param row Индекс строки (0-based)
     * @param col Индекс колонки (0-based) или имя колонки
     */
    std::string get(size_t row, const std::string& column_name) const {
        int col_idx = options_.has_header ? column_index(column_name) : 0;
        return get(row, col_idx);
    }

    std::string get(size_t row, int col_idx) const {
        if (row >= data_.size()) {
            throw std::out_of_range("Row index out of range: " + std::to_string(row));
        }
        if (col_idx >= data_[row].size()) {
            throw std::out_of_range("Column index out of range: " + std::to_string(col_idx));
        }
        return data_[row][col_idx];
    }

    /**
     * @brief Чтение колонки с преобразованием в указанный тип
     */
    template<typename T>
    std::vector<T> read_column(const std::string& column_name) const {
        int col_idx = column_index(column_name);
        std::vector<T> result;
        result.reserve(data_.size());

        for (const auto& row : data_) {
            result.push_back(convert_string<T>(row[col_idx]));
        }

        return result;
    }

private:
    std::string file_path_;
    Options options_;
    std::vector<std::string> header_;
    std::vector<std::vector<std::string>> data_;
    std::unordered_map<std::string, int> column_index_map_;

    /**
     * @brief Загрузка и парсинг файла
     */
    void load_file() {
        Logger& logger = Logger::instance();

        try {
            std::ifstream file(file_path_);
            if (!file.is_open()) {
                throw FileNotFoundError(file_path_);
            }

            std::string line;
            size_t line_number = 0;

            // Определение фактического разделителя: если нет заголовка, используем запятую
            char delim = options_.has_header ? options_.delimiter : ',';

            // Чтение заголовка (если есть)
            if (options_.has_header) {
                // Пропускаем пустые строки и комментарии до заголовка
                while (std::getline(file, line)) {
                    line_number++;
                    // Проверка на пустую или состоящую только из пробелов строку
                    if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
                        continue;
                    }
                    // Проверка на комментарий (первый не-пробельный символ)
                    size_t first_non_ws = line.find_first_not_of(" \t\r\n");
                    if (first_non_ws != std::string::npos && line[first_non_ws] == options_.comment_char[0]) {
                        continue;
                    }
                    // Это заголовок
                    header_ = parse_line(line, delim);
                    build_column_index_map();
                    break;
                }
                if (header_.empty()) {
                    throw CsvParseError("Empty file or missing header: " + file_path_);
                }
            }

            // Чтение данных
            while (std::getline(file, line)) {
                line_number++;

                // Пропуск пустых или пробельных строк
                if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
                    continue;
                }

                // Пропуск комментариев (первый не-пробельный символ)
                size_t first_non_ws = line.find_first_not_of(" \t\r\n");
                if (first_non_ws != std::string::npos && line[first_non_ws] == options_.comment_char[0]) {
                    continue;
                }

                try {
                    auto fields = parse_line(line, delim);
                    data_.push_back(fields);
                } catch (const std::exception& e) {
                    if (Logger::instance().should_log(Logger::Level::WARN)) {
                        logger.warn("Failed to parse line " + std::to_string(line_number) +
                                    ": " + e.what());
                    }
                    // Продолжаем чтение
                }
            }

            logger.debug("Loaded CSV file: " + file_path_ +
                         " (" + std::to_string(data_.size()) + " rows, " +
                         std::to_string(header_.size()) + " columns)");

        } catch (const std::exception& e) {
            logger.error("Failed to load CSV file: " + file_path_ + " - " + e.what());
            throw;
        }
    }

    /**
     * @brief Парсинг одной строки CSV с учётом кавычек и разделителя
     * @param line Строка для парсинга
     * @param delimiter Разделитель полей
     */
    std::vector<std::string> parse_line(const std::string& line, char delimiter) const {
        std::vector<std::string> fields;
        std::string field;
        bool in_quotes = false;

        for (size_t i = 0; i < line.size(); ++i) {
            char c = line[i];

            if (in_quotes) {
                if (c == '"') {
                    // Проверяем, не является ли это экранированной кавычкой (две кавычки подряд)
                    if (i + 1 < line.size() && line[i + 1] == '"') {
                        field += '"';
                        i++; // пропускаем следующую кавычку
                    } else {
                        // Закрывающая кавычка
                        in_quotes = false;
                    }
                } else {
                    field += c;
                }
            } else {
                // Вне кавычек
                if (c == delimiter) {
                    fields.push_back(trim(field));
                    field.clear();
                } else if (c == '"') {
                    // Открывающая кавычка (только если поле пустое)
                    if (field.empty()) {
                        in_quotes = true;
                    } else {
                        // Кавычка внутри неограждённого поля — считаем её частью поля
                        field += c;
                    }
                } else {
                    field += c;
                }
            }
        }

        // Последнее поле
        fields.push_back(trim(field));

        return fields;
    }

    /**
     * @brief Обрезка пробелов в строке
     */
    std::string trim(const std::string& s) const {
        if (!options_.trim_whitespace) {
            return s;
        }

        size_t start = s.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) {
            return "";
        }

        size_t end = s.find_last_not_of(" \t\r\n");
        return s.substr(start, end - start + 1);
    }

    /**
     * @brief Построение маппинга имя колонки -> индекс
     */
    void build_column_index_map() {
        column_index_map_.clear();
        for (size_t i = 0; i < header_.size(); ++i) {
            column_index_map_[header_[i]] = static_cast<int>(i);
        }
    }

public:
    /**
     * @brief Преобразование строки в указанный тип
     */
    template<typename T>
    static T convert_string(const std::string& s) {
        if constexpr (std::is_same_v<T, int>) {
            return std::stoi(s);
        } else if constexpr (std::is_same_v<T, long>) {
            return std::stol(s);
        } else if constexpr (std::is_same_v<T, long long>) {
            return std::stoll(s);
        } else if constexpr (std::is_same_v<T, unsigned>) {
            return std::stoul(s);
        } else if constexpr (std::is_same_v<T, unsigned long>) {
            return std::stoul(s);
        } else if constexpr (std::is_same_v<T, unsigned long long>) {
            return std::stoull(s);
        } else if constexpr (std::is_same_v<T, float>) {
            return std::stof(s);
        } else if constexpr (std::is_same_v<T, double>) {
            return std::stod(s);
        } else if constexpr (std::is_same_v<T, long double>) {
            return std::stold(s);
        } else if constexpr (std::is_same_v<T, bool>) {
            std::string lower = s;
            std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
            return lower == "true" || lower == "1" || lower == "yes" || lower == "y";
        } else if constexpr (std::is_same_v<T, std::string>) {
            return s;
        } else {
            static_assert(sizeof(T) == 0, "Unsupported type for convert_string");
        }
    }
};
