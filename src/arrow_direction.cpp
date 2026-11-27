#include "arrow_direction.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/photo.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace fs = std::filesystem;

namespace arrow_dir {

namespace {

constexpr double kPi = 3.14159265358979323846;

fs::path toFsPath(const std::string& utf8_path) {
#if defined(_WIN32)
    return fs::u8path(utf8_path);
#else
    return fs::path(utf8_path);
#endif
}

std::string trim(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string toLowerAscii(std::string s) {
    for (char& ch : s) {
        if (static_cast<unsigned char>(ch) < 128) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
    }
    return s;
}

bool readFileBytes(const std::string& path_str, std::vector<uchar>& out_bytes) {
    std::ifstream ifs(toFsPath(path_str), std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return false;
    }
    const std::streamsize size = ifs.tellg();
    if (size <= 0) {
        return false;
    }
    out_bytes.resize(static_cast<size_t>(size));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(out_bytes.data()), size));
}

cv::Mat readImageUnicode(const std::string& path_str) {
    std::vector<uchar> buf;
    if (!readFileBytes(path_str, buf)) {
        return cv::Mat();
    }
    return cv::imdecode(buf, cv::IMREAD_COLOR);
}

bool isImageFile(const fs::path& p) {
    if (!fs::is_regular_file(p)) {
        return false;
    }
    const std::string ext = toLowerAscii(p.extension().u8string());
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" ||
           ext == ".bmp" || ext == ".tif" || ext == ".tiff" || ext == ".webp";
}

// Letterbox 缩放（与 Ultralytics YOLO 预处理完全一致）
struct LetterboxInfo {
    cv::Mat image;
    float scale = 1.0f;
    int pad_x   = 0;
    int pad_y   = 0;
};

LetterboxInfo letterbox(const cv::Mat& src, int target_size = 640) {
    LetterboxInfo info;
    const int orig_h = src.rows;
    const int orig_w = src.cols;

    info.scale = std::min(static_cast<float>(target_size) / orig_w,
                          static_cast<float>(target_size) / orig_h);
    const int new_w = static_cast<int>(std::round(orig_w * info.scale));
    const int new_h = static_cast<int>(std::round(orig_h * info.scale));

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    const int dw = target_size - new_w;
    const int dh = target_size - new_h;
    const int top    = dh / 2;
    const int bottom = dh - top;
    const int left   = dw / 2;
    const int right  = dw - left;

    info.pad_x = left;
    info.pad_y = top;
    cv::copyMakeBorder(resized, info.image, top, bottom, left, right,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return info;
}

// 解析单行标签内容：支持方向 ID、中英文名称、或 11 列 YOLO 关键点格式
int parseLabelLineValue(const std::string& line) {
    std::istringstream iss(line);
    std::vector<std::string> parts;
    std::string tok;
    while (iss >> tok) {
        parts.push_back(tok);
    }
    if (parts.empty()) {
        return -1;
    }

    // 兼容原项目 services.py 的 YOLO 关键点标注格式：
    // cls cx cy w h tail_x tail_y tail_conf head_x head_y head_conf
    if (parts.size() >= 11) {
        try {
            const float tail_x = std::stof(parts[5]);
            const float tail_y = std::stof(parts[6]);
            const float head_x = std::stof(parts[8]);
            const float head_y = std::stof(parts[9]);
            const double angle = calculateAngle({tail_x, tail_y}, {head_x, head_y});
            return determineDirectionId(angle);
        } catch (...) {
            // 回退到常规解析
        }
    }

    // 单值或最后一个字段
    int dir = parseDirectionToken(parts.back());
    if (dir != -1) {
        return dir;
    }
    return parseDirectionToken(parts.front());
}

struct LabelSource {
    bool is_directory   = false;
    int global_expected = -1; // 单值模式（所有图片共用一个预设方向）
    std::unordered_map<std::string, int> per_stem_map; // 按主文件名（不含扩展名）映射
    fs::path dir_path;
};

LabelSource loadLabelSource(const std::string& label_path_str) {
    LabelSource src;
    const fs::path lp = toFsPath(label_path_str);

    // 情况 1：直接传入方向字面量（如 "6" 或 "向下"）而非文件路径
    if (!fs::exists(lp)) {
        src.global_expected = parseDirectionToken(label_path_str);
        return src;
    }

    // 情况 2：标签文件夹（每张图对应一个同名 .txt）
    if (fs::is_directory(lp)) {
        src.is_directory = true;
        src.dir_path = lp;
        return src;
    }

    // 情况 3：单个 .txt 标签文件
    std::ifstream ifs(lp);
    if (!ifs.is_open()) {
        return src;
    }

    std::vector<std::string> non_empty_lines;
    std::string line;
    while (std::getline(ifs, line)) {
        // 去除 UTF-8 BOM
        if (non_empty_lines.empty() && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xEF &&
            static_cast<unsigned char>(line[1]) == 0xBB &&
            static_cast<unsigned char>(line[2]) == 0xBF) {
            line.erase(0, 3);
        }
        line = trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        non_empty_lines.push_back(line);
    }

    if (non_empty_lines.empty()) {
        return src;
    }

    // 如果只有一行，先检查是不是 "文件名 标签" 映射，否则当作全局预设方向
    if (non_empty_lines.size() == 1) {
        const std::string& only = non_empty_lines[0];
        std::string normalized = only;
        std::replace(normalized.begin(), normalized.end(), ',', ' ');
        std::replace(normalized.begin(), normalized.end(), '\t', ' ');
        std::istringstream iss(normalized);
        std::vector<std::string> parts;
        std::string tok;
        while (iss >> tok) {
            parts.push_back(tok);
        }
        if (parts.size() == 2 && parseDirectionToken(parts[0]) == -1) {
            const int dir = parseDirectionToken(parts[1]);
            if (dir != -1) {
                const std::string stem = toFsPath(parts[0]).stem().u8string();
                src.per_stem_map[stem] = dir;
                src.global_expected = dir; // 单图调用时也兜底可用
                return src;
            }
        }
        src.global_expected = parseLabelLineValue(only);
        return src;
    }

    // 多行：解析为 "文件名 标签" 映射（支持空格、制表符、逗号分隔）
    for (const std::string& raw : non_empty_lines) {
        std::string normalized = raw;
        std::replace(normalized.begin(), normalized.end(), ',', ' ');
        std::replace(normalized.begin(), normalized.end(), '\t', ' ');
        std::istringstream iss(normalized);
        std::string key, val;
        if (iss >> key >> val) {
            const int dir = parseDirectionToken(val);
            if (dir != -1) {
                const std::string stem = toFsPath(key).stem().u8string();
                src.per_stem_map[stem] = dir;
            }
        }
    }
    return src;
}

int resolveExpectedDirection(const LabelSource& src, const fs::path& image_path) {
    const std::string stem = image_path.stem().u8string();

    if (src.is_directory) {
        const fs::path txt = src.dir_path / toFsPath(stem + ".txt");
        if (fs::exists(txt)) {
            std::ifstream ifs(txt);
            std::string line;
            while (std::getline(ifs, line)) {
                line = trim(line);
                if (!line.empty() && line[0] != '#') {
                    return parseLabelLineValue(line);
                }
            }
        }
        return -1;
    }

    auto it = src.per_stem_map.find(stem);
    if (it != src.per_stem_map.end()) {
        return it->second;
    }
    return src.global_expected;
}

// 按模型路径与角度阈值缓存检测器实例，避免外部反复调用简化函数时重复加载 ONNX
std::shared_ptr<ArrowDirectionDetector> getCachedDetector(
    const std::string& model_path,
    double angle_tolerance_deg) {
    static std::mutex cache_mutex;
    static std::unordered_map<std::string, std::shared_ptr<ArrowDirectionDetector>> cache;

    const std::string key = model_path + "|" + std::to_string(angle_tolerance_deg);
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    auto detector = std::make_shared<ArrowDirectionDetector>(
        model_path, PreprocessConfig{}, angle_tolerance_deg);
    cache[key] = detector;
    return detector;
}

} // namespace

// ============================================================================
// 数学与方向映射函数
// ============================================================================

double calculateAngle(const cv::Point2f& tail, const cv::Point2f& head) {
    // y 轴取反：保证左右不变，上下方向符合笛卡尔坐标系（向右为 0°，逆时针为正）
    return std::atan2(-(head.y - tail.y), head.x - tail.x) * 180.0 / kPi;
}

double calculateAngleDiff(double angle1_deg, double angle2_deg) {
    // 计算两个方向角之间的最小圆周夹角，范围 [0°, 180°]
    double diff = std::fmod(angle1_deg - angle2_deg + 180.0, 360.0);
    if (diff < 0.0) {
        diff += 360.0;
    }
    diff -= 180.0;
    return std::fabs(diff);
}

double directionIdToAngle(int direction_id) {
    switch (direction_id) {
        case 0: return    0.0; // 向右
        case 1: return   45.0; // 右上
        case 2: return   90.0; // 向上
        case 3: return  135.0; // 左上
        case 4: return  180.0; // 向左
        case 5: return -135.0; // 左下
        case 6: return  -90.0; // 向下
        case 7: return  -45.0; // 右下
        default: return 0.0;
    }
}

int determineDirectionId(double angle_deg) {
    if (angle_deg > -22.5 && angle_deg <= 22.5) {
        return 0; // 向右
    } else if (angle_deg > 22.5 && angle_deg <= 67.5) {
        return 1; // 右上
    } else if (angle_deg > 67.5 && angle_deg <= 112.5) {
        return 2; // 向上
    } else if (angle_deg > 112.5 && angle_deg <= 157.5) {
        return 3; // 左上
    } else if (angle_deg > 157.5 || angle_deg <= -157.5) {
        return 4; // 向左
    } else if (angle_deg > -157.5 && angle_deg <= -112.5) {
        return 5; // 左下
    } else if (angle_deg > -112.5 && angle_deg <= -67.5) {
        return 6; // 向下
    } else if (angle_deg > -67.5 && angle_deg <= -22.5) {
        return 7; // 右下
    }
    return -1;
}

std::string directionIdToName(int direction_id) {
    switch (direction_id) {
        case 0: return "向右(0)";
        case 1: return "右上(1)";
        case 2: return "向上(2)";
        case 3: return "左上(3)";
        case 4: return "向左(4)";
        case 5: return "左下(5)";
        case 6: return "向下(6)";
        case 7: return "右下(7)";
        default: return "未知(-1)";
    }
}

int parseDirectionToken(const std::string& token) {
    const std::string t = trim(token);
    if (t.empty()) {
        return -1;
    }

    // 1. 尝试直接解析数字 0~7
    try {
        size_t pos = 0;
        const int id = std::stoi(t, &pos);
        if (pos == t.size() && id >= 0 && id <= 7) {
            return id;
        }
    } catch (...) {
    }

    // 2. 中文方向词
    if (t == "向右" || t == "右" || t == "朝右") return 0;
    if (t == "右上" || t == "朝右上") return 1;
    if (t == "向上" || t == "上" || t == "朝上") return 2;
    if (t == "左上" || t == "朝左上") return 3;
    if (t == "向左" || t == "左" || t == "朝左") return 4;
    if (t == "左下" || t == "朝左下") return 5;
    if (t == "向下" || t == "下" || t == "朝下") return 6;
    if (t == "右下" || t == "朝右下") return 7;

    // 3. 英文方向词
    const std::string low = toLowerAscii(t);
    if (low == "right" || low == "r") return 0;
    if (low == "up_right" || low == "upright" || low == "ur") return 1;
    if (low == "up" || low == "u") return 2;
    if (low == "up_left" || low == "upleft" || low == "ul") return 3;
    if (low == "left" || low == "l") return 4;
    if (low == "down_left" || low == "downleft" || low == "dl") return 5;
    if (low == "down" || low == "d") return 6;
    if (low == "down_right" || low == "downright" || low == "dr") return 7;

    return -1;
}

// ============================================================================
// ArrowDirectionDetector 实现
// ============================================================================

ArrowDirectionDetector::ArrowDirectionDetector(
    const std::string& model_path,
    const PreprocessConfig& preprocess_cfg,
    double angle_tolerance_deg,
    float conf_threshold,
    float iou_threshold,
    float kpt_threshold)
    : preprocess_cfg_(preprocess_cfg),
      angle_tolerance_deg_(angle_tolerance_deg),
      conf_threshold_(conf_threshold),
      iou_threshold_(iou_threshold),
      kpt_threshold_(kpt_threshold) {
    try {
        std::vector<uchar> model_bytes;
        if (!readFileBytes(model_path, model_bytes)) {
            loaded_ = false;
            return;
        }
        net_ = cv::dnn::readNetFromONNX(model_bytes);
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        loaded_ = !net_.empty();
    } catch (...) {
        loaded_ = false;
    }
}

cv::Mat ArrowDirectionDetector::preprocess(const cv::Mat& bgr_image) const {
    if (bgr_image.empty()) {
        return cv::Mat();
    }

    cv::Mat img = bgr_image.clone();

    // 1. 减弱反光（金属表面高光抑制）
    //    在 HSV 空间检测高亮且低饱和度区域，使用 TELEA 修复并与原图柔和融合，
    //    既能削弱局部刺眼反光，又避免破坏正常金属纹理与箭头轮廓。
    if (preprocess_cfg_.enable_glare_suppression) {
        cv::Mat hsv;
        cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
        std::vector<cv::Mat> hsv_channels;
        cv::split(hsv, hsv_channels);

        cv::Mat high_v, low_s, glare_mask;
        cv::threshold(hsv_channels[2], high_v, preprocess_cfg_.glare_v_thresh, 255, cv::THRESH_BINARY);
        cv::threshold(hsv_channels[1], low_s, preprocess_cfg_.glare_s_thresh, 255, cv::THRESH_BINARY_INV);
        cv::bitwise_and(high_v, low_s, glare_mask);

        const int glare_pixels = cv::countNonZero(glare_mask);
        const int total_pixels = img.rows * img.cols;
        // 仅当存在局部反光（占画面 0.01% ~ 25%）时才做修复，防止整图过曝误伤
        if (glare_pixels > std::max(10, total_pixels / 10000) &&
            glare_pixels < total_pixels / 4) {
            cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
            cv::dilate(glare_mask, glare_mask, kernel);

            cv::Mat inpainted;
            cv::inpaint(img, glare_mask, inpainted, 3.0, cv::INPAINT_TELEA);
            const double alpha = std::clamp(static_cast<double>(preprocess_cfg_.glare_blend_alpha), 0.0, 1.0);
            cv::addWeighted(inpainted, alpha, img, 1.0 - alpha, 0.0, img);
        }
    }

    // 2. 减弱磨损 / 对比度退化（Lab 亮度通道 CLAHE 局部对比度增强）
    //    增强浅刻/磨损箭头的边缘对比度，同时保持色彩不失真。
    if (preprocess_cfg_.enable_wear_enhancement) {
        cv::Mat lab;
        cv::cvtColor(img, lab, cv::COLOR_BGR2Lab);
        std::vector<cv::Mat> lab_channels;
        cv::split(lab, lab_channels);

        auto clahe = cv::createCLAHE(
            preprocess_cfg_.clahe_clip_limit,
            cv::Size(preprocess_cfg_.clahe_tile_size, preprocess_cfg_.clahe_tile_size));
        clahe->apply(lab_channels[0], lab_channels[0]);

        cv::merge(lab_channels, lab);
        cv::cvtColor(lab, img, cv::COLOR_Lab2BGR);
    }

    // 3. 减弱模糊（非锐化掩蔽 USM，提升箭尾与箭尖边缘清晰度）
    if (preprocess_cfg_.enable_blur_sharpening && preprocess_cfg_.sharpen_amount > 0.0) {
        cv::Mat blurred;
        cv::GaussianBlur(img, blurred, cv::Size(0, 0), preprocess_cfg_.sharpen_sigma);
        const double amount = preprocess_cfg_.sharpen_amount;
        cv::addWeighted(img, 1.0 + amount, blurred, -amount, 0.0, img);
    }

    return img;
}

ArrowCheckResult ArrowDirectionDetector::detectImage(
    const cv::Mat& bgr_image,
    const std::string& name) const {
    ArrowCheckResult res;
    res.filename = name;

    if (!loaded_) {
        res.message = "模型未加载成功";
        return res;
    }
    if (bgr_image.empty()) {
        res.message = "输入图像为空";
        return res;
    }

    // 内部单次推理辅助 lambda
    auto runSingleInference = [&](const cv::Mat& input_img, ArrowCheckResult& out_res) -> bool {
        const LetterboxInfo lb = letterbox(input_img, input_size_);
        cv::Mat blob = cv::dnn::blobFromImage(
            lb.image, 1.0 / 255.0, cv::Size(input_size_, input_size_),
            cv::Scalar(), /*swapRB=*/true, /*crop=*/false);

        cv::Mat output;
        {
            auto& mutable_net = const_cast<cv::dnn::Net&>(net_);
            mutable_net.setInput(blob);
            output = mutable_net.forward();
        }

        // 输出维度应为 [1, 11, 8400]：
        // [cx, cy, w, h, conf, tail_x, tail_y, tail_conf, head_x, head_y, head_conf]
        if (output.dims != 3 || output.size[1] < 11) {
            out_res.message = "模型输出维度不符合预期";
            return false;
        }

        const int num_channels = output.size[1]; // 11
        const int num_anchors  = output.size[2]; // 8400
        cv::Mat mat(num_channels, num_anchors, CV_32F, output.ptr<float>());
        cv::Mat transposed = mat.t(); // [8400, 11]

        std::vector<cv::Rect> boxes;
        std::vector<float> scores;
        std::vector<int> row_indices;

        for (int i = 0; i < num_anchors; ++i) {
            const float* row = transposed.ptr<float>(i);
            const float conf = row[4];
            if (conf < conf_threshold_) {
                continue;
            }
            const float cx = row[0];
            const float cy = row[1];
            const float w  = row[2];
            const float h  = row[3];
            const int left = static_cast<int>(std::round(cx - w * 0.5f));
            const int top  = static_cast<int>(std::round(cy - h * 0.5f));
            boxes.emplace_back(left, top, static_cast<int>(std::round(w)), static_cast<int>(std::round(h)));
            scores.push_back(conf);
            row_indices.push_back(i);
        }

        if (boxes.empty()) {
            out_res.message = "未检测到箭头目标";
            return false;
        }

        std::vector<int> nms_indices;
        cv::dnn::NMSBoxes(boxes, scores, conf_threshold_, iou_threshold_, nms_indices);
        if (nms_indices.empty()) {
            out_res.message = "NMS 后无有效箭头目标";
            return false;
        }

        std::sort(nms_indices.begin(), nms_indices.end(), [&](int a, int b) {
            return scores[a] > scores[b];
        });

        for (int idx : nms_indices) {
            const float* row = transposed.ptr<float>(row_indices[idx]);
            const float tail_x    = (row[5] - lb.pad_x) / lb.scale;
            const float tail_y    = (row[6] - lb.pad_y) / lb.scale;
            const float tail_conf = row[7];
            const float head_x    = (row[8] - lb.pad_x) / lb.scale;
            const float head_y    = (row[9] - lb.pad_y) / lb.scale;
            const float head_conf = row[10];

            if (tail_conf < kpt_threshold_ || head_conf < kpt_threshold_) {
                continue;
            }

            // 步骤 4：方向角计算
            out_res.tail_point = {tail_x, tail_y};
            out_res.head_point = {head_x, head_y};
            out_res.confidence = scores[idx];
            out_res.angle_deg  = calculateAngle(out_res.tail_point, out_res.head_point);
            out_res.detected_direction = determineDirectionId(out_res.angle_deg);

            if (out_res.detected_direction != -1) {
                out_res.message = "检测成功";
                return true;
            }
        }

        out_res.message = "关键点置信度不足，无法计算方向";
        return false;
    };

    // 步骤 2 & 3：优先使用预处理图像（减弱反光、磨损与模糊）推理；
    // 若未检出则自动回退到原图兜底，兼顾极端反光/磨损与正常图像。
    cv::Mat processed = preprocess(bgr_image);
    if (runSingleInference(processed, res)) {
        return res;
    }

    const bool any_preprocess_enabled =
        preprocess_cfg_.enable_glare_suppression ||
        preprocess_cfg_.enable_wear_enhancement ||
        preprocess_cfg_.enable_blur_sharpening;
    if (any_preprocess_enabled && runSingleInference(bgr_image, res)) {
        res.message = "检测成功（原图回退）";
        return res;
    }

    return res;
}

ArrowCheckResult ArrowDirectionDetector::checkImage(
    const std::string& image_path,
    int expected_direction) const {
    if (expected_direction < 0 || expected_direction > 7) {
        const fs::path p = toFsPath(image_path);
        ArrowCheckResult res;
        res.image_path = image_path;
        res.filename = p.filename().u8string();
        res.expected_direction = expected_direction;
        res.is_correct = false;
        res.message = "预设标签方向无效";
        return res;
    }

    ArrowCheckResult res = checkImageByAngle(image_path, directionIdToAngle(expected_direction));
    res.expected_direction = expected_direction;
    return res;
}

ArrowCheckResult ArrowDirectionDetector::checkImageByAngle(
    const std::string& image_path,
    double expected_angle_deg) const {
    const fs::path p = toFsPath(image_path);
    cv::Mat img = readImageUnicode(image_path);

    ArrowCheckResult res;
    res.image_path = image_path;
    res.filename = p.filename().u8string();
    res.expected_angle_deg = expected_angle_deg;
    res.expected_direction = determineDirectionId(expected_angle_deg);

    if (img.empty()) {
        res.is_correct = false;
        res.message = "无法读取图像文件";
        return res;
    }

    res = detectImage(img, res.filename);
    res.image_path = image_path;
    res.expected_angle_deg = expected_angle_deg;
    res.expected_direction = determineDirectionId(expected_angle_deg);

    // 步骤 5 & 6：角度偏差比对（偏差 <= 阈值判定为正，超过阈值判定为负）
    if (res.detected_direction == -1) {
        res.is_correct = false;
        res.angle_diff_deg = 180.0;
        res.message = "未检测到有效箭头方向（判定为负）";
    } else {
        res.angle_diff_deg = calculateAngleDiff(res.angle_deg, expected_angle_deg);
        if (res.angle_diff_deg <= angle_tolerance_deg_) {
            res.is_correct = true;
            res.message = "角度偏差在阈值内（判定为正/正常）";
        } else {
            res.is_correct = false;
            res.message = "角度偏差超过阈值（判定为负/安装缺陷）";
        }
    }
    return res;
}

ArrowCheckResult ArrowDirectionDetector::checkImageWithLabelFile(
    const std::string& image_path,
    const std::string& label_txt_path) const {
    const LabelSource src = loadLabelSource(label_txt_path);
    const int expected = resolveExpectedDirection(src, toFsPath(image_path));
    return checkImage(image_path, expected);
}

std::vector<ArrowCheckResult> ArrowDirectionDetector::checkPath(
    const std::string& image_or_dir_path,
    const std::string& label_path) const {
    std::vector<ArrowCheckResult> results;
    const fs::path input_path = toFsPath(image_or_dir_path);
    const LabelSource label_src = loadLabelSource(label_path);

    if (!fs::exists(input_path)) {
        ArrowCheckResult err;
        err.image_path = image_or_dir_path;
        err.is_correct = false;
        err.message = "输入图片或文件夹路径不存在";
        results.push_back(err);
        return results;
    }

    std::vector<fs::path> image_files;
    if (fs::is_directory(input_path)) {
        for (const auto& entry : fs::directory_iterator(input_path)) {
            if (isImageFile(entry.path())) {
                image_files.push_back(entry.path());
            }
        }
        std::sort(image_files.begin(), image_files.end());
    } else {
        image_files.push_back(input_path);
    }

    results.reserve(image_files.size());
    for (const fs::path& img_p : image_files) {
        const int expected = resolveExpectedDirection(label_src, img_p);
        results.push_back(checkImage(img_p.u8string(), expected));
    }
    return results;
}

// ============================================================================
// 极简对外接口实现
// ============================================================================

bool checkArrowDirection(
    const std::string& image_or_dir_path,
    const std::string& label_path,
    const std::string& model_path,
    double angle_tolerance_deg) {
    const auto results = checkArrowDirectionBatch(
        image_or_dir_path, label_path, model_path, angle_tolerance_deg);
    if (results.empty()) {
        return false;
    }
    for (const auto& r : results) {
        if (!r.is_correct) {
            return false;
        }
    }
    return true;
}

std::vector<ArrowCheckResult> checkArrowDirectionBatch(
    const std::string& image_or_dir_path,
    const std::string& label_path,
    const std::string& model_path,
    double angle_tolerance_deg) {
    auto detector = getCachedDetector(model_path, angle_tolerance_deg);
    return detector->checkPath(image_or_dir_path, label_path);
}

} // namespace arrow_dir
