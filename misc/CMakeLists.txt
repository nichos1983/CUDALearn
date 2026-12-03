# misc/CMakeLists.txt
# 定义一个小函数，用于创建 misc 下的独立可执行文件
function(add_misc_example name)
    add_executable(${name} "${CMAKE_CURRENT_SOURCE_DIR}/${name}/${name}.cu")
    # 头文件搜索路径包含 misc/common（如果示例引用了 common.cuh）
    target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/common")
endfunction()

# 逐个添加示例
add_misc_example(shared_mem)
add_misc_example(stream)
add_misc_example(vec_add)
add_misc_example(warp_shuffle)
