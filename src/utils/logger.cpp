#include "utils/logger.hpp"
#include <iostream>
#include <iomanip>
#include <ctime>

#ifdef USE_SPDLOG
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/basic_file_sink.h>
#endif

#include <mutex>

Logger& Logger::instance() {
    static Logger instance;
    return instance;
}

Logger::Logger()
    : current_level_(Level::INFO)
    , output_stream_(&std::cerr) {
    // output_stream_ указывает на stderr по умолчанию
}

Logger::~Logger() {
    if (file_stream_.is_open()) {
        file_stream_.close();
    }
}

void Logger::set_level(Level level) {
    current_level_ = level;

    #ifdef USE_SPDLOG
    if (spdlogger_) {
        switch (level) {
            case Level::DEBUG: spdlogger_->set_level(spdlog::level::debug); break;
            case Level::INFO:  spdlogger_->set_level(spdlog::level::info); break;
            case Level::WARN:  spdlogger_->set_level(spdlog::level::warn); break;
            case Level::ERROR: spdlogger_->set_level(spdlog::level::err); break;
        }
    }
    #endif
}

bool Logger::should_log(Level level) const {
    return static_cast<int>(level) >= static_cast<int>(current_level_);
}

Logger::Level Logger::get_level() const {
    return current_level_;
}

void Logger::set_output(const std::string& file_path) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (file_stream_.is_open()) {
        file_stream_.close();
    }

    if (file_path == "stderr" || file_path == "stdout") {
        output_stream_ = &std::cerr;
    } else {
        file_stream_.open(file_path, std::ios::out | std::ios::app);
        if (!file_stream_.is_open()) {
            std::cerr << "Failed to open log file: " << file_path << std::endl;
            output_stream_ = &std::cerr;
        } else {
            output_stream_ = &file_stream_;
        }
    }

    #ifdef USE_SPDLOG
    // Переконфигурируем spdlog если нужно
    if (spdlogger_) {
        spdlogger_->flush_on(spdlog::level::info);
    }
    #endif
}

void Logger::log(Level level, const std::string& message) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Преобразуем уровень в строку
    std::string level_str = level_to_string(level);

    // Формируем сообщение с временной меткой
    std::ostringstream oss;
    oss << "[" << timestamp() << "] "
        << "[" << level_str << "] "
        << message << std::endl;

    // Выводим
    (*output_stream_) << oss.str();
    output_stream_->flush();

    #ifdef USE_SPDLOG
    if (spdlogger_) {
        switch (level) {
            case Level::DEBUG: spdlogger_->debug(message); break;
            case Level::INFO:  spdlogger_->info(message); break;
            case Level::WARN:  spdlogger_->warn(message); break;
            case Level::ERROR: spdlogger_->error(message); break;
        }
    }
    #endif
}

void Logger::log_elapsed(const std::string& stage, std::chrono::steady_clock::time_point start) {
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start
    ).count();
    info(stage + " completed in " + std::to_string(elapsed) + " ms");
}

std::string Logger::level_to_string(Level level) const {
    switch (level) {
        case Level::DEBUG: return "DEBUG";
        case Level::INFO:  return "INFO";
        case Level::WARN:  return "WARN";
        case Level::ERROR: return "ERROR";
        default: return "UNKNOWN";
    }
}

std::string Logger::timestamp() const {
    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()
    ) % 1000;

    std::tm tm_buf;
#ifdef _WIN32
    localtime_s(&tm_buf, &time_t);
#else
    localtime_r(&time_t, &tm_buf);
#endif

    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S");
    oss << "." << std::setfill('0') << std::setw(3) << ms.count();
    return oss.str();
}
