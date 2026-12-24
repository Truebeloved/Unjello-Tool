cmake_minimum_required(VERSION 3.16)
project(UnJelloOFX LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(UnJello MODULE src/unjello_ofx.cpp)
target_include_directories(UnJello PRIVATE include)

set_target_properties(UnJello PROPERTIES
    PREFIX ""
    SUFFIX ".ofx"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/UnJello.ofx.bundle/Contents/Win64"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/UnJello.ofx.bundle/Contents/Win64"
)
