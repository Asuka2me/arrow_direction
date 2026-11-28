#include "include/arrow_direction.h"

#include <iomanip>
#include <iostream>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#endif

int main() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
#endif

    // 测试图片路径（可填单张图片路径，或整个图片文件夹路径）
    const std::string image_path = "F:/software/JetBrains/program/fdj--main/箭头方向/箭头方向";
    // 标签路径（可填 label.txt 路径，或直接填方向如 "向上" / "向下"）
    const std::string label_path = "F:/software/JetBrains/program/fdj--main/箭头方向/箭头方向/label.txt";

    // 批量调用模型检测（如果 image_path 是单张图，results 里就只有 1 条结果）
    const auto results = arrow_dir::checkArrowDirectionBatch(image_path, label_path);
    if (results.empty()) {
        std::cerr << "未找到可检测的图片：" << image_path << "\n";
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

    // 如果只测单张图、只需要 bool 结果，直接用这一行即可：
    // bool ok = arrow_dir::checkArrowDirection("F:/software/JetBrains/program/fdj--main/箭头方向/箭头方向/1.jpg", label_path);

    return 0;
}
