#include "arrow_direction.h"

#include <iomanip>
#include <iostream>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#endif

int main() {
#if defined(_WIN32)
    // 让 Windows 控制台正确显示 UTF-8 中文输出
    SetConsoleOutputCP(CP_UTF8);
#endif

    // 1. 数据集目录和标签文件路径（使用 UTF-8 字符串，路径用正斜杠 / 避免转义）
    const std::string dataset_dir = "F:/software/JetBrains/program/fdj--main/箭头方向/箭头方向";
    const std::string label_file  = "F:/software/JetBrains/program/fdj--main/箭头方向/箭头方向/label.txt";

    // =========================================================================
    // 示例 1：单张图片极简调用（直接返回 bool：true=正常，false=缺陷）
    // =========================================================================
    const std::string single_img = dataset_dir + "/1.jpg";
    bool single_ok = arrow_dir::checkArrowDirection(single_img, label_file);
    std::cout << "=== 示例 1：单张图片检测 ===\n";
    std::cout << single_img << " -> "
              << (single_ok ? "正常(true)" : "缺陷(false)") << "\n\n";

    // =========================================================================
    // 示例 2：批量测试整个数据集文件夹，获取每张图的详细结果
    // =========================================================================
    std::cout << "=== 示例 2：批量测试整个数据集 ===\n";
    const auto results = arrow_dir::checkArrowDirectionBatch(dataset_dir, label_file);
    if (results.empty()) {
        std::cerr << "未在目录中找到图片：" << dataset_dir << "\n";
        return 1;
    }

    int pass_count = 0;
    for (const auto& r : results) {
        if (r.is_correct) {
            ++pass_count;
        }
        std::cout << "[" << (r.is_correct ? "正/正常" : "负/缺陷") << "] "
                  << std::setw(6) << std::left << r.filename
                  << " | 预测=" << arrow_dir::directionIdToName(r.detected_direction)
                  << " (" << std::fixed << std::setprecision(1) << r.angle_deg << "°)"
                  << " | 预设=" << arrow_dir::directionIdToName(r.expected_direction)
                  << " (" << r.expected_angle_deg << "°)"
                  << " | 偏差=" << r.angle_diff_deg << "°"
                  << " | 置信度=" << std::setprecision(3) << r.confidence
                  << " | " << r.message << "\n";
    }

    std::cout << "\n汇总: 共 " << results.size() << " 张，正确 " << pass_count
              << " 张，错误 " << (results.size() - pass_count) << " 张。\n";

    return 0;
}
