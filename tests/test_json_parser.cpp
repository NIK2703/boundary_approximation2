#include <gtest/gtest.h>
#include "data_loading/json_parser.hpp"
#include <fstream>
#include <filesystem>

namespace fs = std::filesystem;

class JsonParserTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// Тест успешного парсинга корректного JSON
TEST_F(JsonParserTest, ParseValidJson) {
    std::string json_path = "tests/data/metadata_small.json";
    ASSERT_TRUE(fs::exists(json_path));

    JsonParser parser(json_path);
    Metadata metadata = parser.parse();

    EXPECT_FALSE(metadata.description.empty());
    EXPECT_FALSE(metadata.source.empty());
    EXPECT_EQ(metadata.n_dimensions, 3);
    EXPECT_EQ(metadata.n_points, 9);
    EXPECT_EQ(metadata.n_clusters, 4);
    EXPECT_FALSE(metadata.axis_names.empty());
    EXPECT_FALSE(metadata.units.empty());
    EXPECT_EQ(metadata.axis_names.size(), 3u);
    EXPECT_EQ(metadata.units.size(), 3u);
}

// Тест JSON с минимальными полями
TEST_F(JsonParserTest, ParseMinimalJson) {
    std::string temp_json = "tests/data/temp_minimal.json";
    {
        std::ofstream file(temp_json);
        file << "{\n";
        file << "  \"description\": \"Test dataset\",\n";
        file << "  \"n_dimensions\": 2\n";
        file << "}\n";
    }

    ASSERT_TRUE(fs::exists(temp_json));

    JsonParser parser(temp_json);
    Metadata metadata = parser.parse();

    EXPECT_EQ(metadata.description, "Test dataset");
    EXPECT_EQ(metadata.n_dimensions, 2);
    EXPECT_EQ(metadata.n_points, 0);  // значение по умолчанию
    EXPECT_TRUE(metadata.axis_names.empty());

    fs::remove(temp_json);
}

// Тест отсутствующего файла
TEST_F(JsonParserTest, MissingFile) {
    EXPECT_THROW({
        JsonParser parser("nonexistent.json");
        parser.parse();
    }, FileNotFoundError);
}

// Тест некорректного JSON
TEST_F(JsonParserTest, InvalidJson) {
    std::string temp_json = "tests/data/temp_invalid.json";
    {
        std::ofstream file(temp_json);
        file << "{\n";
        file << "  \"description\": \"Test\",\n";
        file << "  n_dimensions: 3\n";  // отсутствуют кавычки
        file << "}\n";
    }

    ASSERT_TRUE(fs::exists(temp_json));

    JsonParser parser(temp_json);
    EXPECT_THROW(parser.parse(), DataFormatError);

    fs::remove(temp_json);
}

// Тест пустого JSON
TEST_F(JsonParserTest, EmptyJson) {
    std::string temp_json = "tests/data/temp_empty.json";
    {
        std::ofstream file(temp_json);
        file << "{}";
    }

    ASSERT_TRUE(fs::exists(temp_json));

    JsonParser parser(temp_json);
    Metadata metadata = parser.parse();

    EXPECT_TRUE(metadata.description.empty());
    EXPECT_TRUE(metadata.source.empty());
    EXPECT_EQ(metadata.n_dimensions, 0);
    EXPECT_EQ(metadata.n_points, 0);

    fs::remove(temp_json);
}

// Тест извлечения coordinate_system
TEST_F(JsonParserTest, CoordinateSystem) {
    std::string temp_json = "tests/data/temp_coords.json";
    {
        std::ofstream file(temp_json);
        file << "{\n";
        file << "  \"description\": \"Test\",\n";
        file << "  \"coordinate_system\": {\n";
        file << "    \"axis_names\": [\"x\", \"y\", \"z\"],\n";
        file << "    \"units\": [\"mm\", \"mm\", \"mm\"]\n";
        file << "  }\n";
        file << "}\n";
    }

    ASSERT_TRUE(fs::exists(temp_json));

    JsonParser parser(temp_json);
    Metadata metadata = parser.parse();

    ASSERT_EQ(metadata.axis_names.size(), 3u);
    EXPECT_EQ(metadata.axis_names[0], "x");
    EXPECT_EQ(metadata.axis_names[1], "y");
    EXPECT_EQ(metadata.axis_names[2], "z");

    ASSERT_EQ(metadata.units.size(), 3u);
    EXPECT_EQ(metadata.units[0], "mm");
    EXPECT_EQ(metadata.units[1], "mm");
    EXPECT_EQ(metadata.units[2], "mm");

    fs::remove(temp_json);
}

// Тест доступа к сырому JSON
TEST_F(JsonParserTest, RawJsonAccess) {
    std::string json_path = "tests/data/metadata_small.json";
    JsonParser parser(json_path);
    const auto& raw = parser.raw_json();

    EXPECT_TRUE(raw.contains("description"));
    EXPECT_TRUE(raw.contains("n_dimensions"));
    EXPECT_EQ(raw["n_dimensions"], 3);
}
