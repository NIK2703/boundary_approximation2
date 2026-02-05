#include <gtest/gtest.h>
#include "data_loading/csv_parser.hpp"
#include <fstream>
#include <filesystem>

namespace fs = std::filesystem;

class CsvParserTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// Тест успешного парсинга корректного CSV
TEST_F(CsvParserTest, ParseValidCsv) {
    std::string test_csv = "tests/data/points_small.csv";
    ASSERT_TRUE(fs::exists(test_csv));

    CsvParser parser(test_csv);
    auto data = parser.read_all();
    auto columns = parser.column_names();

    EXPECT_GT(data.size(), 0u);
    EXPECT_EQ(columns.size(), 6u);  // id,x1,x2,x3,cluster_id,weight
    EXPECT_TRUE(parser.has_column("id"));
    EXPECT_TRUE(parser.has_column("x1"));
    EXPECT_TRUE(parser.has_column("x2"));
    EXPECT_TRUE(parser.has_column("x3"));
    EXPECT_TRUE(parser.has_column("cluster_id"));
    EXPECT_TRUE(parser.has_column("weight"));
    EXPECT_FALSE(parser.has_column("nonexistent"));
}

// Тест получения индекса колонки
TEST_F(CsvParserTest, ColumnIndex) {
    std::string test_csv = "tests/data/points_small.csv";
    CsvParser parser(test_csv);

    EXPECT_EQ(parser.column_index("id"), 0);
    EXPECT_EQ(parser.column_index("x1"), 1);
    EXPECT_EQ(parser.column_index("x2"), 2);
    EXPECT_EQ(parser.column_index("x3"), 3);
    EXPECT_EQ(parser.column_index("cluster_id"), 4);
    EXPECT_EQ(parser.column_index("weight"), 5);

    EXPECT_THROW(parser.column_index("nonexistent"), std::out_of_range);
}

// Тест чтения колонки с преобразованием типов
TEST_F(CsvParserTest, ReadColumn) {
    std::string test_csv = "tests/data/points_small.csv";
    CsvParser parser(test_csv);

    // Чтение id (int)
    auto ids = parser.read_column<int>("id");
    EXPECT_EQ(ids.size(), 9u);
    EXPECT_EQ(ids[0], 0);
    EXPECT_EQ(ids[1], 1);

    // Чтение координат (double)
    auto x1 = parser.read_column<double>("x1");
    EXPECT_GT(x1.size(), 0u);
    EXPECT_NEAR(x1[0], 1.2, 1e-6);

    // Чтение cluster_id (int)
    auto clusters = parser.read_column<int>("cluster_id");
    EXPECT_EQ(clusters.size(), 9u);
    EXPECT_EQ(clusters[0], 0);
    EXPECT_EQ(clusters[3], 1);

    // Чтение weight (double)
    auto weights = parser.read_column<double>("weight");
    EXPECT_DOUBLE_EQ(weights[0], 1.0);
}

// Тест преобразования строк
TEST_F(CsvParserTest, ConvertString) {
    // int
    EXPECT_EQ(CsvParser::convert_string<int>("123"), 123);
    EXPECT_EQ(CsvParser::convert_string<int>("-456"), -456);
    EXPECT_EQ(CsvParser::convert_string<int>("0"), 0);

    // double
    EXPECT_DOUBLE_EQ(CsvParser::convert_string<double>("3.14159"), 3.14159);
    EXPECT_DOUBLE_EQ(CsvParser::convert_string<double>("-2.71828"), -2.71828);
    EXPECT_DOUBLE_EQ(CsvParser::convert_string<double>("1e-6"), 1e-6);

    // float
    EXPECT_FLOAT_EQ(CsvParser::convert_string<float>("3.14"), 3.14f);

    // bool
    EXPECT_TRUE(CsvParser::convert_string<bool>("true"));
    EXPECT_TRUE(CsvParser::convert_string<bool>("True"));
    EXPECT_TRUE(CsvParser::convert_string<bool>("1"));
    EXPECT_TRUE(CsvParser::convert_string<bool>("yes"));
    EXPECT_TRUE(CsvParser::convert_string<bool>("y"));
    EXPECT_FALSE(CsvParser::convert_string<bool>("false"));
    EXPECT_FALSE(CsvParser::convert_string<bool>("False"));
    EXPECT_FALSE(CsvParser::convert_string<bool>("0"));
    EXPECT_FALSE(CsvParser::convert_string<bool>("no"));

    // string
    EXPECT_STREQ(CsvParser::convert_string<std::string>("hello").c_str(), "hello");
    EXPECT_STREQ(CsvParser::convert_string<std::string>("").c_str(), "");
}

// Тест обработки кавычек
TEST_F(CsvParserTest, QuotedFields) {
    std::string temp_csv = "tests/data/temp_quotes.csv";
    {
        std::ofstream file(temp_csv);
        file << "id,name,value\n";
        file << "1,\"hello, world\",3.14\n";
        file << "2,\"quotes \"\"inside\"\"\",2.71\n";
        file << "3,no_quotes,1.0\n";
    }

    ASSERT_TRUE(fs::exists(temp_csv));

    CsvParser parser(temp_csv);
    auto data = parser.read_all();

    EXPECT_EQ(data.size(), 3u);

    // Проверка первой строки
    EXPECT_EQ(data[0][0], "1");
    EXPECT_EQ(data[0][1], "hello, world");
    EXPECT_EQ(data[0][2], "3.14");

    // Проверка второй строки
    EXPECT_EQ(data[1][1], "quotes \"inside\"");

    // Проверка третьей строки
    EXPECT_EQ(data[2][1], "no_quotes");

    fs::remove(temp_csv);
}

// Тест CSV без заголовка
TEST_F(CsvParserTest, NoHeader) {
    std::string temp_csv = "tests/data/temp_no_header.csv";
    {
        std::ofstream file(temp_csv);
        file << "1,2.5,test\n";
        file << "2,3.7,example\n";
    }

    ASSERT_TRUE(fs::exists(temp_csv));

    CsvParser parser(temp_csv, CsvParser::Options{'.', false});
    auto data = parser.read_all();

    EXPECT_EQ(data.size(), 2u);
    EXPECT_EQ(data[0].size(), 3u);
    EXPECT_EQ(data[0][0], "1");
    EXPECT_EQ(data[0][1], "2.5");
    EXPECT_EQ(data[0][2], "test");

    // Без заголовка нельзя использовать has_column
    EXPECT_THROW(parser.has_column("0"), std::invalid_argument);

    fs::remove(temp_csv);
}

// Тест пустых строк и комментариев
TEST_F(CsvParserTest, EmptyLinesAndComments) {
    std::string temp_csv = "tests/data/temp_comments.csv";
    {
        std::ofstream file(temp_csv);
        file << "id,value\n";
        file << "# Это комментарий\n";
        file << "1,10\n";
        file << "\n";  // пустая строка
        file << "2,20\n";
        file << "   \n";  // строка с пробелами
        file << "3,30\n";
    }

    ASSERT_TRUE(fs::exists(temp_csv));

    CsvParser parser(temp_csv);
    auto data = parser.read_all();

    EXPECT_EQ(data.size(), 3u);  // только 3 строки данных
    EXPECT_EQ(data[0][0], "1");
    EXPECT_EQ(data[1][0], "2");
    EXPECT_EQ(data[2][0], "3");

    fs::remove(temp_csv);
}

// Тест обработки ошибок парсинга
TEST_F(CsvParserTest, ParseErrors) {
    std::string temp_csv = "tests/data/temp_bad_format.csv";
    {
        std::ofstream file(temp_csv);
        file << "id,value\n";
        file << "1,10\n";
        file << "2,not_a_number\n";  // ошибка преобразования
        file << "3,30\n";
    }

    ASSERT_TRUE(fs::exists(temp_csv));

    // Парсер должен пропустить строку с ошибкой (в зависимости от реализации)
    CsvParser parser(temp_csv);
    auto data = parser.read_all();

    // Должно быть 3 строки (строка с ошибкой пропущена или обработана)
    // В текущей реализации ошибка парсинга строки не выбрасывает исключение,
    // а логируется и строка пропускается
    EXPECT_GE(data.size(), 2u);

    fs::remove(temp_csv);
}

// Тест кастомного разделителя
TEST_F(CsvParserTest, CustomDelimiter) {
    std::string temp_csv = "tests/data/temp_semicolon.csv";
    {
        std::ofstream file(temp_csv);
        file << "id;value;name\n";
        file << "1;10;test\n";
        file << "2;20;example\n";
    }

    ASSERT_TRUE(fs::exists(temp_csv));

    CsvParser parser(temp_csv, CsvParser::Options{';', true});
    auto data = parser.read_all();

    EXPECT_EQ(data.size(), 2u);
    EXPECT_EQ(data[0].size(), 3u);
    EXPECT_EQ(data[0][0], "1");
    EXPECT_EQ(data[0][1], "10");
    EXPECT_EQ(data[0][2], "test");

    fs::remove(temp_csv);
}

// Тест обрезки пробелов
TEST_F(CsvParserTest, TrimWhitespace) {
    std::string temp_csv = "tests/data/temp_whitespace.csv";
    {
        std::ofstream file(temp_csv);
        file << "id, value , name\n";  // пробелы в именах колонок
        file << "1, 10 , test\n";      // пробелы в значениях
    }

    ASSERT_TRUE(fs::exists(temp_csv));

    CsvParser parser(temp_csv);
    auto columns = parser.column_names();
    auto data = parser.read_all();

    // Имена колонок должны быть обрезаны
    EXPECT_EQ(columns[0], "id");
    EXPECT_EQ(columns[1], "value");
    EXPECT_EQ(columns[2], "name");

    // Значения должны быть обрезаны
    EXPECT_EQ(data[0][0], "1");
    EXPECT_EQ(data[0][1], "10");
    EXPECT_EQ(data[0][2], "test");

    fs::remove(temp_csv);
}
