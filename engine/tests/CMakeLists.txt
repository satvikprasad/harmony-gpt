# Each test is a plain executable that returns non-zero on failure.
# Run them with: ctest --test-dir build

add_executable(test_model test_model.cpp)
target_link_libraries(test_model PRIVATE harmony::engine)
add_test(NAME test_model COMMAND test_model)
