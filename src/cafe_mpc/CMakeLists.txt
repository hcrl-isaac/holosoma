cmake_minimum_required(VERSION 3.22)
project(cafe_mpc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND ${Python_EXECUTABLE} -c "import os, cmeel, pybind11; print(os.path.join(os.path.dirname(os.path.dirname(cmeel.__file__)), 'cmeel.prefix') + ';' + pybind11.get_cmake_dir())"
  OUTPUT_VARIABLE _paths OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(GET _paths 0 CMEEL_PREFIX)
list(GET _paths 1 pybind11_DIR)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED)

pybind11_add_module(_core cpp/plant.cpp cpp/solver.cpp cpp/bindings.cpp)
target_include_directories(_core SYSTEM PRIVATE ${CMEEL_PREFIX}/include ${CMEEL_PREFIX}/include/eigen3)
target_link_directories(_core PRIVATE ${CMEEL_PREFIX}/lib)
target_link_libraries(_core PRIVATE pinocchio_default pinocchio_parsers OpenMP::OpenMP_CXX)
# 16-byte alignment matches the prebuilt Pinocchio library, whose objects cross into this code compiled with AVX
target_compile_definitions(_core PRIVATE EIGEN_MAX_ALIGN_BYTES=16 EIGEN_DONT_PARALLELIZE)
target_compile_options(_core PRIVATE -O3 -march=native -Wall -Wextra)
set_target_properties(_core PROPERTIES
  BUILD_RPATH "${CMEEL_PREFIX}/lib"
  INSTALL_RPATH "$ORIGIN/../cmeel.prefix/lib")
install(TARGETS _core DESTINATION cafe_mpc)
