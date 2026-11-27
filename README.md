# Arrow Direction C++ SDK

基于 OpenCV DNN（ONNX）封装的纯 C++ 零件箭头方向检测库，完整实现以下流程：

`输入图像 -> 图像预处理（减弱反光、磨损与模糊） -> 关键点检测（箭尾/箭头） -> 方向角计算 -> 方向比对 -> 输出正常(true) / 安装缺陷(false)`

## 目录结构

```text
arrow_direction/
├── CMakeLists.txt                   # CMake 编译配置（静态库 + 命令行测试程序）
├── include/
│   └── arrow_direction.h            # 对外 C++ 接口头文件
├── src/
│   ├── arrow_direction.cpp          # 核心算法实现（预处理 + ONNX 推理 + 方向比对）
│   └── main.cpp                     # 命令行测试工具
├── models/
│   └── arrow_model.onnx             # 由原 arrow_model.pt 导出的 ONNX 模型（C++ 直接加载）
├── test_data/
│   └── sample_labels.txt            # 示例标签文件
└── scripts/
    └── verify_with_opencv_dnn.py    # Python 等价验证脚本（用于在本机直接验证算法与模型）
```

> **为什么需要 `.onnx` 而不是直接读 `.pt`？**  
> 原项目的 `arrow_model.pt` 是 PyTorch/Ultralytics 的 Python pickle 权重文件，C++ 无法直接解析。已将其无损导出为 `models/arrow_model.onnx`（opset 12，输入 `[1,3,640,640]`，输出 `[1,11,8400]`），C++ 只需 OpenCV 自带的 `cv::dnn` 即可直接推理，无需额外安装 PyTorch/LibTorch。

---

## 对外调用接口

### 1. 极简调用（直接返回 `bool`：正确 / 错误）

```cpp
#include "arrow_direction.h"
#include <iostream>

int main() {
    // 模型路径已设为默认固定值 DEFAULT_MODEL_PATH，可以不传第 3 个参数
    bool ok = arrow_dir::checkArrowDirection(
        "F:/software/JetBrains/program/fdj--main/箭头方向/箭头方向/2.jpg",
        "F:/software/JetBrains/program/arrow_direction/test_data/sample_labels.txt"
    );
    std::cout << (ok ? "方向正确（正常）" : "方向错误（安装缺陷）") << std::endl;
    return 0;
}
```

### 2. 批量调用（支持传入文件夹，获取每张图详情）

```cpp
auto results = arrow_dir::checkArrowDirectionBatch(
    "F:/software/JetBrains/program/fdj--main/箭头方向/箭头方向",
    "F:/software/JetBrains/program/arrow_direction/test_data/sample_labels.txt"
);
for (const auto& r : results) {
    // r.is_correct: true=正常, false=安装缺陷
    // r.detected_direction / r.expected_direction: 0~7 (-1 表示未检出)
}
```

### 3. 方向 ID、标准角度与标签 `.txt` 支持格式

- **8 方向定义与标准角度**：`0: 向右(0°)`、`1: 右上(45°)`、`2: 向上(90°)`、`3: 左上(135°)`、`4: 向左(180°)`、`5: 左下(-135°)`、`6: 向下(-90°)`、`7: 右下(-45°)`
- **角度偏差判定规则**：计算实际方向角与预设方向角的最小圆周夹角（0°~180°），默认阈值为 **`20°`**（`DEFAULT_ANGLE_TOLERANCE_DEG = 20.0`）：
  - 偏差 `<= 20°`：判定为**正**（`true` / 正常）
  - 偏差 `> 20°` 或未检出：判定为**负**（`false` / 安装缺陷）
- **标签 `.txt` 支持 4 种写法**：
  1. 单行预设方向：`向下` / `6` / `down`
  2. 多行映射（文件夹批量测试）：`1.jpg 向上` 或 `1.jpg,2`
  3. 原项目 YOLO 11 列关键点标注格式：`cls cx cy w h tail_x tail_y tail_conf head_x head_y head_conf`
  4. 标签文件夹路径：自动按主文件名匹配 `标签目录/<图片名>.txt`

---

## 如何编译与测试

### 方式 A：C++ 编译运行（需要 OpenCV C++ 开发包）

> 注意：Windows 下 OpenCV 官方预编译包为 **MSVC** 构建，请使用 Visual Studio（MSVC）或与之 ABI 匹配的 OpenCV（MinGW 构建的 OpenCV 才可配 MinGW g++）。

```powershell
cd F:\software\JetBrains\program\arrow_direction
cmake -B build -DOpenCV_DIR="你的OpenCV路径/build/x64/vc16/lib"
cmake --build build --config Release

# 单图测试
.\build\Release\arrow_direction_cli.exe `
    "F:\software\JetBrains\program\fdj--main\箭头方向\箭头方向\2.jpg" `
    "F:\software\JetBrains\program\arrow_direction\test_data\sample_labels.txt"

# 文件夹批量测试
.\build\Release\arrow_direction_cli.exe `
    "F:\software\JetBrains\program\fdj--main\箭头方向\箭头方向" `
    "F:\software\JetBrains\program\arrow_direction\test_data\sample_labels.txt"
```

### 方式 B：立即在本机验证模型与预处理逻辑（无需等 C++ 链接）

```powershell
D:\software\anc_env\envs\arrow\python.exe F:\software\JetBrains\program\arrow_direction\scripts\verify_with_opencv_dnn.py
```
