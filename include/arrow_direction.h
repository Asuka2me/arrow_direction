#pragma once

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include <string>
#include <vector>

namespace arrow_dir {

// 默认固定模型路径（相对于可执行文件或工程根目录，调用方也可通过参数覆盖）
inline constexpr const char* DEFAULT_MODEL_PATH =
    "F:/software/JetBrains/program/arrow_direction/models/arrow_model.onnx";

// 默认角度偏差阈值（度）：实际方向与预设正确方向偏差 <= 20° 判定为正，超过 20° 判定为负
inline constexpr double DEFAULT_ANGLE_TOLERANCE_DEG = 20.0;

// 8 方向定义（与原 Python 算法保持完全一致：向右为 0°，逆时针为正）
enum class DirectionId : int {
    Unknown   = -1,
    Right     = 0,  // 向右  (-22.5,  22.5]
    UpRight   = 1,  // 右上  ( 22.5,  67.5]
    Up        = 2,  // 向上  ( 67.5, 112.5]
    UpLeft    = 3,  // 左上  (112.5, 157.5]
    Left      = 4,  // 向左  (> 157.5 或 <= -157.5)
    DownLeft  = 5,  // 左下  (-157.5, -112.5]
    Down      = 6,  // 向下  (-112.5,  -67.5]
    DownRight = 7   // 右下  ( -67.5,  -22.5]
};

// 图像预处理配置（对应流程图：减弱反光、磨损与模糊）
struct PreprocessConfig {
    bool enable_glare_suppression = true;  // 减弱反光（高光区域检测 + 柔和修复融合）
    bool enable_wear_enhancement  = true;  // 减弱磨损/对比度退化（Lab 通道 CLAHE）
    bool enable_blur_sharpening   = true;  // 减弱模糊（轻度保边去噪 + USM 锐化）

    // 减弱反光参数
    int glare_v_thresh      = 235;   // HSV V 通道高光阈值
    int glare_s_thresh      = 40;    // HSV S 通道低饱和度阈值
    float glare_blend_alpha = 0.55f; // 修复结果与原图的融合权重 (0~1)

    // 减弱磨损参数（CLAHE）
    double clahe_clip_limit = 1.8;
    int clahe_tile_size     = 8;

    // 减弱模糊参数（USM 锐化）
    double sharpen_sigma    = 1.0;
    double sharpen_amount   = 0.35;
};

// 单张图片的检测与比对结果
struct ArrowCheckResult {
    std::string image_path;
    std::string filename;
    bool is_correct           = false; // true: 判定为正(方向正常); false: 判定为负(角度偏差超阈值或检测失败)
    int detected_direction    = -1;    // 检测出的方向 ID (0~7, -1 表示未检测到)
    int expected_direction    = -1;    // 标签/预设方向 ID (0~7, -1 表示标签解析失败)
    double angle_deg          = 0.0;   // 实际检测出的方向角（度）
    double expected_angle_deg = 0.0;   // 预设正确方向的标准角度（度）
    double angle_diff_deg     = 180.0; // 实际方向与预设方向的角度偏差（0°~180°）
    float confidence          = 0.0f;  // 目标检测置信度
    cv::Point2f tail_point{0.0f, 0.0f};
    cv::Point2f head_point{0.0f, 0.0f};
    std::string message;               // 人类可读的状态说明
};

// 数学与标签辅助函数
double calculateAngle(const cv::Point2f& tail, const cv::Point2f& head);
double calculateAngleDiff(double angle1_deg, double angle2_deg);
double directionIdToAngle(int direction_id);
int determineDirectionId(double angle_deg);
std::string directionIdToName(int direction_id);
int parseDirectionToken(const std::string& token);

// 核心检测器类（推荐在高频/批量调用时复用同一个实例，模型只加载一次）
class ArrowDirectionDetector {
public:
    explicit ArrowDirectionDetector(
        const std::string& model_path = DEFAULT_MODEL_PATH,
        const PreprocessConfig& preprocess_cfg = PreprocessConfig{},
        double angle_tolerance_deg = DEFAULT_ANGLE_TOLERANCE_DEG,
        float conf_threshold = 0.10f,
        float iou_threshold  = 0.50f,
        float kpt_threshold  = 0.10f);

    bool isLoaded() const { return loaded_; }
    double angleToleranceDeg() const { return angle_tolerance_deg_; }

    // 步骤 2：图像预处理（减弱反光、磨损与模糊）
    cv::Mat preprocess(const cv::Mat& bgr_image) const;

    // 步骤 2~4：对内存中的 BGR 图像执行预处理 + 关键点检测 + 方向角计算
    ArrowCheckResult detectImage(const cv::Mat& bgr_image, const std::string& name = "") const;

    // 步骤 1~6：输入单张图片路径 + 预设方向 ID，按角度偏差阈值（默认 20°）判定正负
    ArrowCheckResult checkImage(const std::string& image_path, int expected_direction) const;

    // 步骤 1~6：输入单张图片路径 + 任意预设角度（度），按角度偏差阈值（默认 20°）判定正负
    ArrowCheckResult checkImageByAngle(const std::string& image_path, double expected_angle_deg) const;

    // 步骤 1~6：输入单张图片路径 + 标签 txt 路径，返回方向比对结果
    ArrowCheckResult checkImageWithLabelFile(
        const std::string& image_path,
        const std::string& label_txt_path) const;

    // 步骤 1~6：输入图片路径或文件夹路径 + 标签 txt（或标签文件夹），返回每张图的比对结果
    std::vector<ArrowCheckResult> checkPath(
        const std::string& image_or_dir_path,
        const std::string& label_path) const;

private:
    cv::dnn::Net net_;
    bool loaded_ = false;
    PreprocessConfig preprocess_cfg_;
    double angle_tolerance_deg_ = DEFAULT_ANGLE_TOLERANCE_DEG;
    float conf_threshold_       = 0.10f;
    float iou_threshold_        = 0.50f;
    float kpt_threshold_        = 0.10f;
    int input_size_             = 640;
};

// ============================================================================
// 极简对外接口（内部按模型路径与阈值缓存检测器，避免重复加载模型）
// ============================================================================

/**
 * 判断图片（或文件夹下所有图片）的箭头方向是否满足预设方向的角度偏差阈值（默认 20°）。
 *
 * @param image_or_dir_path   待检测图片路径，或包含多张图片的文件夹路径
 * @param label_path          标签 txt 文件路径（支持单值、YOLO 关键点格式、或 "文件名 标签" 多行映射），或标签文件夹路径
 * @param model_path          ONNX 模型路径（默认使用固定路径 DEFAULT_MODEL_PATH，通常无需传入）
 * @param angle_tolerance_deg 角度偏差阈值（度），默认 20.0°；偏差 <= 阈值判定为正(true)，超过则判定为负(false)
 * @return true 表示判定为正（方向正确）；false 表示判定为负（角度偏差超阈值或检测失败）
 */
bool checkArrowDirection(
    const std::string& image_or_dir_path,
    const std::string& label_path,
    const std::string& model_path = DEFAULT_MODEL_PATH,
    double angle_tolerance_deg = DEFAULT_ANGLE_TOLERANCE_DEG);

/**
 * 批量接口：返回每张图片的详细检测与比对结果。
 */
std::vector<ArrowCheckResult> checkArrowDirectionBatch(
    const std::string& image_or_dir_path,
    const std::string& label_path,
    const std::string& model_path = DEFAULT_MODEL_PATH,
    double angle_tolerance_deg = DEFAULT_ANGLE_TOLERANCE_DEG);

} // namespace arrow_dir
