#include "arrow_direction.h"

#include <iomanip>
#include <iostream>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#endif

int main(int argc, char* argv[]) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
#endif

    if (argc < 3) {
        std::cout << "用法:\n"
                  << "  arrow_direction_cli <图片路径或文件夹> <标签txt或文件夹> [模型onnx路径]\n\n"
                  << "示例:\n"
                  << "  arrow_direction_cli test.jpg label.txt\n"
                  << "  arrow_direction_cli ./images ./labels.txt ./models/arrow_model.onnx\n";
        return 2;
    }

    const std::string image_path = argv[1];
    const std::string label_path = argv[2];
    const std::string model_path = (argc >= 4) ? argv[3] : arrow_dir::DEFAULT_MODEL_PATH;

    const auto results = arrow_dir::checkArrowDirectionBatch(image_path, label_path, model_path);
    if (results.empty()) {
        std::cerr << "未找到可检测的图片。\n";
        return 1;
    }

    int pass_count = 0;
    for (const auto& r : results) {
        if (r.is_correct) {
            ++pass_count;
        }
        std::cout << "[" << (r.is_correct ? "正/正常" : "负/缺陷") << "] "
                  << r.filename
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

    return (pass_count == static_cast<int>(results.size())) ? 0 : 1;
}
