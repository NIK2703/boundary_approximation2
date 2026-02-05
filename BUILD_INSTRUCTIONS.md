# Инструкции по сборке и тестированию

## Требуемые зависимости

### Обязательные

1. **CMake** 3.18 или выше
   - Ubuntu/Debian: `sudo apt-get install cmake`
   - Windows: Скачать с https://cmake.org/download/
   - macOS: `brew install cmake`

2. **Компилятор C++17**
   - Ubuntu/Debian: `sudo apt-get install g++-9` или новее
   - Windows: Visual Studio 2019/2022 или MinGW-w64
   - macOS: Xcode 11+ или `brew install gcc`

3. **Eigen3** (линейная алгебра)
   - Ubuntu/Debian: `sudo apt-get install libeigen3-dev`
   - Windows: vcpkg `vcpkg install eigen3`
   - macOS: `brew install eigen`

4. **yaml-cpp** (парсинг YAML)
   - Ubuntu/Debian: `sudo apt-get install libyaml-cpp-dev`
   - Windows: vcpkg `vcpkg install yaml-cpp`
   - macOS: `brew install yaml-cpp`

5. **nlohmann_json** (JSON парсинг)
   - Ubuntu/Debian: `sudo apt-get install nlohmann-json3-dev`
   - Windows: vcpkg `vcpkg install nlohmann-json`
   - macOS: `brew install nlohmann-json`

### Опциональные

6. **spdlog** (продвинутое логирование)
   - Ubuntu/Debian: `sudo apt-get install libspdlog-dev`
   - Windows: vcpkg `vcpkg install spdlog`
   - macOS: `brew install spdlog`

7. **Google Test** (тестирование)
   - Ubuntu/Debian: `sudo apt-get install libgtest-dev`
   - Windows: vcpkg `vcpkg install gtest`
   - macOS: `brew install googletest`

## Сборка

### Linux/macOS

```bash
# 1. Установка зависимостей (Ubuntu/Debian)
sudo apt-get update
sudo apt-get install -y cmake g++ libeigen3-dev libyaml-cpp-dev \
    nlohmann-json3-dev libspdlog-dev libgtest-dev

# 2. Клонирование или переход в директорию проекта
cd /path/to/papers

# 3. Создание build директории
mkdir -p build
cd build

# 4. Конфигурация CMake
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON

# 5. Сборка
cmake --build . --parallel $(nproc)

# 6. Установка (опционально)
sudo cmake --install .
```

### Windows (Visual Studio)

```powershell
# 1. Установка зависимостей через vcpkg (если не установлен)
git clone https://github.com/Microsoft/vcpkg.git
cd vcpkg
.\bootstrap-vcpkg.bat
.\vcpkg integrate install
.\vcpkg install eigen3 yaml-cpp nlohmann-json spdlog gtest

# 2. Сборка
mkdir build
cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=C:/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
cmake --build . --config Release --parallel
```

### Windows (MinGW-w64)

```powershell
# Убедитесь, что mingw-w64 установлен и в PATH
# Установите зависимости через MSYS2:
# pacman -S mingw-w64-x86_64-eigen3 mingw-w64-x86_64-yaml-cpp \
#          mingw-w64-x86_64-nlohmann-json mingw-w64-x86_64-spdlog \
#          mingw-w64-x86_64-gtest

mkdir build
cd build
cmake .. -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
mingw32-make -j$(nproc)
```

### macOS

```bash
# Установка зависимостей через Homebrew
brew install cmake eigen yaml-cpp nlohmann-json spdlog googletest

# Сборка
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
cmake --build . --parallel $(sysctl -n hw.ncpu)
```

## Запуск основной программы

```bash
# После сборки
./load_data path/to/config.yaml --log-level info

# Пример с тестовыми данными
./load_data data/example/config.yaml --log-level debug
```

## Запуск тестов

### Linux/macOS

```bash
cd build
ctest --output-on-failure --verbose
# или
./tests/run_tests
```

### Windows

```powershell
cd build
ctest --output-on-failure --verbose
# или
tests\run_tests.exe
```

### Использование скриптов

```bash
# Linux/macOS
chmod +x run_tests.sh
./run_tests.sh

# Windows
run_tests.bat
```

## Проверка успешной сборки

После успешной сборки в директории `build/` должны появиться:

```
build/
├── load_data              # Основной исполняемый файл
├── tests/
│   └── run_tests          # Исполняемый файл тестов
├── CMakeCache.txt
└── ... (другие файлы CMake)
```

## Устранение неполадок

### Ошибка: "Could NOT find Eigen3"

**Решение**: Установите Eigen3 или укажите путь вручную:
```bash
cmake .. -DEigen3_DIR=/path/to/eigen3/share/eigen3/cmake
```

### Ошибка: "Could NOT find yaml-cpp"

**Решение**: Установите yaml-cpp или укажите путь:
```bash
cmake .. -Dyaml-cpp_DIR=/path/to/yaml-cpp/lib/cmake/yaml-cpp
```

### Ошибка компиляции: "fatal error: gtest/gtest.h: No such file"

**Решение**: Установите Google Test или отключите тесты:
```bash
cmake .. -DBUILD_TESTS=OFF
```

### Ошибка: "undefined reference to `nlohmann::json::...`"

**Решение**: Убедитесь, что nlohmann_json найден и линкуется. В CMakeLists.txt используется `nlohmann_json::nlohmann_json`.

### Ошибка в Windows: "cannot find -lstdc++"

**Решение**: Используйте правильный генератор CMake:
```bash
cmake .. -G "MinGW Makefiles"
```

## Сборка без тестов

Если не нужно собирать тесты:

```bash
cmake .. -DBUILD_TESTS=OFF
cmake --build . --parallel
```

## Сборка в Debug режиме

Для отладки:

```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTS=ON
cmake --build . --parallel
```

## Генерация документации Doxygen

```bash
# Установите Doxygen
sudo apt-get install doxygen  # Ubuntu/Debian
brew install doxygen          # macOS

# Генерация
cd docs
doxygen Doxyfile

# Откройте docs/html/index.html в браузере
```

## Проверка покрытия кода тестами (опционально)

```bash
# Сборка с покрытием
cd build
cmake .. -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTS=ON -DCMAKE_CXX_FLAGS="--coverage"
cmake --build . --parallel

# Запуск тестов
ctest

# Генерация отчёта (требуется gcovr)
gcovr -r . --html-details -o coverage.html
# или
gcovr -r . --xml -o coverage.xml
```

## Чистка

```bash
# Удаление build директории
rm -rf build

# Или очистка внутри build
cd build
cmake --build . --target clean
```

## Быстрая проверка (если зависимости уже установлены)

```bash
mkdir -p build && cd build && \
cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON && \
cmake --build . --parallel && \
ctest --output-on-failure
```

---

**Примечание**: Если у вас возникли проблемы со сборкой, проверьте, что все зависимости установлены и доступны в PATH. Для Windows рекомендуется использовать vcpkg для управления зависимостями.
