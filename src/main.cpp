#include "arrow_direction.h"

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#include <shellapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "shell32.lib")
#endif

static std::vector<std::string> getUtf8Args(int argc, char* argv[]) {
    std::vector<std::string> result;
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (!wargv) {
        for (int i = 0; i < argc; ++i) {
            result.emplace_back(argv[i]);
        }
        return result;
    }
    for (int i = 0; i < wargc; ++i) {
        const int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
        if (len > 1) {
            std::string s(static_cast<size_t>(len - 1), '\0');
            WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, s.data(), len, nullptr, nullptr);
            result.push_back(std::move(s));
        } else {
            result.emplace_back();
        }
    }
    LocalFree(wargv);
    return result;
}
#else
static std::vector<std::string> getUtf8Args(int argc, char* argv[]) {
    std::vector<std::string> result;
    for (int i = 0; i < argc; ++i) {
        result.emplace_back(argv[i]);
    }
    return result;
}
#endif

int main(int argc, char* argv[]) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
#endif

    const std::vector<std::string> args = getUtf8Args(argc, argv);
    if (args.size() < 3) {
        std::cout << "用法:\n"
                  << "  arrow_direction_cli <图片路径或文件夹> <标签txt或文件夹> [模型onnx路径]\n\n"
                  << "示例:\n"
                  << "  arrow_direction_cli test.jpg label.txt\n"
                  << "  arrow_direction_cli ./images ./labels.txt ./models/arrow_model.onnx\n";
        return 2;
    }

    const std::string image_path = args[1];
    const std::string label_path = args[2];
    const std::string model_path = (args.size() >= 4) ? args[3] : arrow_dir::DEFAULT_MODEL_PATH;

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
