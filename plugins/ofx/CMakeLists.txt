cmake_minimum_required(VERSION 3.16)
project(UnJelloOFX LANGUAGES CXX)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(UnJello MODULE src/unjello_ofx.cpp)
target_include_directories(UnJello PRIVATE include)

if (MINGW)
    target_compile_options(UnJello PRIVATE -O2)
    target_link_options(UnJello PRIVATE -s -static -static-libgcc -static-libstdc++)
endif()

set_target_properties(UnJello PROPERTIES
    PREFIX ""
    SUFFIX ".ofx"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/UnJello.ofx.bundle/Contents/Win64"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/UnJello.ofx.bundle/Contents/Win64"
)

if (WIN32)
    add_executable(test_ofx_host tests/test_ofx_host.cpp)
    target_include_directories(test_ofx_host PRIVATE include)
    if (MINGW)
        target_compile_options(test_ofx_host PRIVATE -O2)
    endif()
    set_target_properties(test_ofx_host PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/tests"
    )
endif()
