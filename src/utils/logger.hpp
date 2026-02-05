#pragma once

#include <string>
#include <ostream>
#include <mutex>
#include <memory>
#include <fstream>
#include <chrono>
#include <sstream>

// Включение spdlog если доступен
#ifdef USE_SPDLOG
    #include <spdlog/spdlog.h>
    #include <spdlog/sinks/stdout_color_sinks.h>
    #include <spdlog/sinks/basic_file_sink.h>
#endif

#include "../data_loading/types.hpp"

// Forward declaration
class Logger;

/**
 * @brief Синглтон логгер для модуля загрузки данных
 */
class Logger {
public:
    enum class Level {
        DEBUG,
        INFO,
        WARN,
        ERROR
    };

    /**
     * @brief Получение экземпляра логгера (синглтон)
     */
    static Logger& instance();

    /**
     * @brief Установка уровня логирования
     */
    void set_level(Level level);
    Level get_level() const;

    /**
     * @brief Установка вывода (stderr или файл)
     * @param file_path "stderr" для консоли, или путь к файлу
     */
    void set_output(const std::string& file_path);

    /**
     * @brief Основной метод логирования
     */
    void log(Level level, const std::string& message);

    /**
     * @brief Проверка, нужно ли логировать сообщение заданного уровня
     */
    bool should_log(Level level) const;

    /**
     * @brief Уровни логирования
     */
    void debug(const std::string& msg) { log(Level::DEBUG, msg); }
    void info(const std::string& msg) { log(Level::INFO, msg); }
    void warn(const std::string& msg) { log(Level::WARN, msg); }
    void error(const std::string& msg) { log(Level::ERROR, msg); }

    /**
     * @brief Логирование с временем выполнения
     * @param stage Название этапа
     * @param start Время начала этапа
     */
    void log_elapsed(const std::string& stage, std::chrono::steady_clock::time_point start);

    /**
     * @brief Деструктор
     */
    ~Logger();

private:
    Logger();  // приватный конструктор (синглтон)
    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

    // Внутренние методы
    std::string level_to_string(Level level) const;
    std::string timestamp() const;

    // Поля
    Level current_level_;
    std::ostream* output_stream_;       // Указатель (не владеет)
    std::ofstream file_stream_;         // Владеет файловым потоком
    std::mutex mutex_;

    #ifdef USE_SPDLOG
    std::shared_ptr<spdlog::logger> spdlogger_;
    #endif
};
