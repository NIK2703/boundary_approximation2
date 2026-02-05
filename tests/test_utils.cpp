#include <gtest/gtest.h>
#include "utils/logger.hpp"
#include "utils/timer.hpp"
#include <sstream>
#include <fstream>
#include <filesystem>
#include <thread>

namespace fs = std::filesystem;

class LoggerTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Сохраняем оригинальный уровень (как enum)
        original_level = Logger::instance().get_level();
    }

    void TearDown() override {
        // Восстанавливаем оригинальный уровень и вывод
        Logger::instance().set_level(original_level);
        Logger::instance().set_output("stderr");
    }

    Logger::Level original_level;
};

// Тест установки уровня логирования
TEST_F(LoggerTest, SetLogLevel) {
    Logger::instance().set_level(Logger::Level::DEBUG);
    // Не должно быть исключений
    SUCCEED();
}

// Тест установки вывода в файл
TEST_F(LoggerTest, SetOutputToFile) {
    std::string temp_file = "tests/data/temp_log.txt";

    Logger::instance().set_output(temp_file);
    Logger::instance().info("Test message");

    Logger::instance().set_output("stderr");

    // Проверяем, что файл создан и содержит сообщение
    EXPECT_TRUE(fs::exists(temp_file));

    std::ifstream file(temp_file);
    std::string content((std::istreambuf_iterator<char>(file)),
                        std::istreambuf_iterator<char>());
    file.close();

    EXPECT_NE(content.find("Test message"), std::string::npos);

    fs::remove(temp_file);
}

// Тест различных уровней логирования
TEST_F(LoggerTest, LogLevels) {
    std::string temp_file = "tests/data/temp_log_levels.txt";
    Logger::instance().set_output(temp_file);
    Logger::instance().set_level(Logger::Level::DEBUG);

    Logger::instance().debug("Debug message");
    Logger::instance().info("Info message");
    Logger::instance().warn("Warn message");
    Logger::instance().error("Error message");

    Logger::instance().set_output("stderr");

    std::ifstream file(temp_file);
    std::string content((std::istreambuf_iterator<char>(file)),
                        std::istreambuf_iterator<char>());
    file.close();

    EXPECT_NE(content.find("Debug message"), std::string::npos);
    EXPECT_NE(content.find("Info message"), std::string::npos);
    EXPECT_NE(content.find("Warn message"), std::string::npos);
    EXPECT_NE(content.find("Error message"), std::string::npos);

    fs::remove(temp_file);
}

// Тест singleton
TEST(LoggerSingletonTest, SingletonPattern) {
    Logger& logger1 = Logger::instance();
    Logger& logger2 = Logger::instance();
    EXPECT_EQ(&logger1, &logger2);
}

class TimerTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// Тест таймера
TEST_F(TimerTest, BasicTiming) {
    Timer timer;
    timer.reset();

    // Делаем паузу
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    double elapsed = timer.elapsed_ms();
    EXPECT_GE(elapsed, 10.0);
    EXPECT_LT(elapsed, 50.0);  // не должно быть слишком долгим
}

// Тест now()
TEST_F(TimerTest, NowMethod) {
    Timer timer;
    auto start = timer.now();

    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    auto end = timer.now();
    EXPECT_GT(end, start);
}

// Тест сброса
TEST_F(TimerTest, Reset) {
    Timer timer;
    timer.reset();

    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    double elapsed1 = timer.elapsed_ms();
    timer.reset();

    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    double elapsed2 = timer.elapsed_ms();

    // После сброса elapsed2 должен быть меньше elapsed1
    EXPECT_LT(elapsed2, elapsed1);
    EXPECT_GE(elapsed2, 5.0);
}
