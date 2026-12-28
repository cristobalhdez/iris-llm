cmake_minimum_required(VERSION 3.20)
project(iris LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(iris-quantize src/quantize.cpp)
target_compile_options(iris-quantize PRIVATE -O2 -Wall -Wextra)

add_executable(iris-tokenize src/tok_main.cpp src/itok.cpp)
target_include_directories(iris-tokenize PRIVATE src)
target_compile_options(iris-tokenize PRIVATE -O2 -Wall -Wextra)

find_package(Vulkan REQUIRED)

find_program(GLSLC glslc)
find_program(SPIRV_VAL spirv-val)

set(SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")
# Compute shaders: all src/shaders/*.comp (including the opt-in FA2 online V2
# kernels fa2_d512_online_v2.comp / fa2_d256_online_v2.comp and V3 kernels
# fa2_d512_online_v3.comp / fa2_d256_online_v3.comp) are auto-registered
# by this GLOB, compiled with glslc and validated with spirv-val below.
file(GLOB SHADER_SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/shaders/*.comp")
file(GLOB SHADER_INCLUDES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/shaders/*.glsl")

set(SHADER_OUTS "")
get_filename_component(GLSLC_NAME "${GLSLC}" NAME)
get_filename_component(SPIRV_VAL_NAME "${SPIRV_VAL}" NAME)
foreach(SRC ${SHADER_SOURCES})
  get_filename_component(SH_NAME "${SRC}" NAME_WE)
  set(OUT "${SHADER_OUT_DIR}/${SH_NAME}.spv")
  add_custom_command(
    OUTPUT "${OUT}"
    COMMAND "${GLSLC}" -fshader-stage=compute --target-env=vulkan1.3 -I "${CMAKE_SOURCE_DIR}/src/shaders" "${SRC}" -o "${OUT}"
    COMMAND "${SPIRV_VAL}" "${OUT}"
    DEPENDS "${SRC}" ${SHADER_INCLUDES}
    COMMENT "glslc + spirv-val ${SH_NAME}"
  )
  list(APPEND SHADER_OUTS "${OUT}")
endforeach()
add_custom_target(iris-shaders ALL DEPENDS ${SHADER_OUTS})

add_executable(iris-run src/main.cpp src/model.cpp src/draft.cpp src/vk.cpp src/itok.cpp)
target_include_directories(iris-run PRIVATE src)
target_compile_options(iris-run PRIVATE -O2 -Wall -Wextra)
target_compile_definitions(iris-run PRIVATE IRIS_SHADER_DIR="${SHADER_OUT_DIR}")
target_link_libraries(iris-run PRIVATE Vulkan::Vulkan)
add_dependencies(iris-run iris-shaders)

add_executable(iris-serve src/serve.cpp src/model.cpp src/draft.cpp src/vk.cpp src/itok.cpp)
target_include_directories(iris-serve PRIVATE src)
target_compile_options(iris-serve PRIVATE -O2 -Wall -Wextra)
target_compile_definitions(iris-serve PRIVATE IRIS_SHADER_DIR="${SHADER_OUT_DIR}")
target_link_libraries(iris-serve PRIVATE Vulkan::Vulkan)
add_dependencies(iris-serve iris-shaders)

add_executable(iris-bench src/bench.cpp src/vk.cpp)
target_include_directories(iris-bench PRIVATE src)
target_compile_options(iris-bench PRIVATE -O2 -Wall -Wextra)
target_compile_definitions(iris-bench PRIVATE IRIS_SHADER_DIR="${SHADER_OUT_DIR}")
target_link_libraries(iris-bench PRIVATE Vulkan::Vulkan)
add_dependencies(iris-bench iris-shaders)
