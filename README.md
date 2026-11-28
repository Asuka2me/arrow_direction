# Arrow Direction C++ SDK（箭头方向检测库）

基于 OpenCV DNN（ONNX）封装的纯 C++ 零件箭头方向检测库，不依赖 Python 或 PyTorch/LibTorch。

**处理流程**：
`输入图像 -> 图像预处理（减弱反光、磨损与模糊） -> 关键点检测（箭尾/箭头） -> 方向角计算 -> 与预设方向比对 -> 输出 正常(true) / 缺陷(false)`

---

## 1. 目录结构与交付文件

```text
arrow_direction/
├── CMakeLists.txt              # CMake 构建配置（静态库 + 示例程序）
├── include/
│   └── arrow_direction.h       # 对外 C++ 接口头文件
├── src/
│   ├── arrow_direction.cpp     # 核心算法实现（预处理 + ONNX 推理 + 方向比对）
│   ├── main.cpp                # 命令行测试工具（arrow_direction_cli）
│   └── dataset_test.cpp        # 数据集批量测试示例（dataset_test）
├── models/
│   └── arrow_model.onnx        # ONNX 模型文件（输入 [1,3,640,640]，输出 [1,11,8400]）
└── test.cpp                    # 最小调用示例（test_app）
```

> **对外集成最小必需文件**：`include/arrow_direction.h`、`src/arrow_direction.cpp`、`models/arrow_model.onnx`（如使用 CMake，可一并引入 `CMakeLists.txt`）。

---

## 2. 环境依赖

- **编译器**：支持 C++17（MSVC / GCC / Clang）
- **OpenCV**：需包含 `core`、`imgproc`、`imgcodecs`、`photo`、`dnn` 模块（支持 OpenCV 4.x / 5.x）
- **CMake**：>= 3.16（可选，手动加入工程时不需要）

---

## 3. 外部工程如何接入

### 方式一：CMake 工程接入（推荐）

将 `arrow_direction` 文件夹放到你的工程目录下，在你的 `CMakeLists.txt` 中加入：

```cmake
add_subdirectory(arrow_direction)
target_link_libraries(你的目标名 PRIVATE arrow_direction)
```

### 方式二：VS / Qt Creator 等 IDE 直接接入

1. 将 `include/arrow_direction.h` 和 `src/arrow_direction.cpp` 添加到你的 C++ 工程中。
2. 在工程配置中将 `include` 目录加入头文件搜索路径，并链接本机 OpenCV 库（`core`、`imgproc`、`imgcodecs`、`photo`、`dnn`）。
3. 确保运行时程序能找到 OpenCV 的动态库（`.dll` / `.so`）以及 `models/arrow_model.onnx`。

---

## 4. 函数调用说明

### 4.1 极简调用：输入图片路径和标签路径，返回 `true` / `false`

```cpp
#include "arrow_direction.h"
#include <iostream>

int main() {
    // 返回值：true = 方向正确（正常），false = 方向错误（安装缺陷或未检出）
    bool ok = arrow_dir::checkArrowDirection(
        "D:/data/1.jpg",                   // 参数1：单张图片路径（或图片文件夹路径）
        "D:/data/label.txt",               // 参数2：标签路径（或直接传方向如 "向上"）
        "D:/app/models/arrow_model.onnx"   // 参数3：ONNX 模型路径（跨机器部署请显式传入）
    );

    std::cout << (ok ? "正确（正常）" : "错误（缺陷）") << std::endl;
    return 0;
}
```

- 内部会按 `model_path` 和角度阈值自动缓存模型实例，多次调用**不会重复加载模型**。
- 可选第 4 个参数 `angle_tolerance_deg`（默认 `20.0` 度）：自定义允许的最大角度偏差阈值。

### 4.2 批量 / 详情调用：获取每张图的角度、偏差与置信度

```cpp
#include "arrow_direction.h"
#include <iostream>

int main() {
    auto results = arrow_dir::checkArrowDirectionBatch(
        "D:/data/images_dir",              // 图片文件夹路径（也支持单张图片）
        "D:/data/label.txt",               // 标签文件路径
        "D:/app/models/arrow_model.onnx"   // ONNX 模型路径
    );

    for (const auto& r : results) {
        std::cout << r.filename
                  << " | 结果=" << (r.is_correct ? "正常" : "缺陷")
                  << " | 预测=" << arrow_dir::directionIdToName(r.detected_direction)
                  << " (" << r.angle_deg << "°)"
                  << " | 预设=" << arrow_dir::directionIdToName(r.expected_direction)
                  << " (" << r.expected_angle_deg << "°)"
                  << " | 偏差=" << r.angle_diff_deg << "°"
                  << " | 置信度=" << r.confidence
                  << " | " << r.message << "\n";
    }
    return 0;
}
```

### 4.3 直接检测内存中的 `cv::Mat`（适合相机实时采集流）

```cpp
arrow_dir::ArrowDirectionDetector detector("D:/app/models/arrow_model.onnx");
arrow_dir::ArrowCheckResult res = detector.detectImage(bgr_frame, "frame_001");
// res.detected_direction: 0~7（-1 表示未检出）
// res.angle_deg: 实际检测角度
```

---

## 5. 方向定义、判定规则与标签格式

### 5.1 8 方向 ID 与标准角度

| 方向 ID | 中文名称 | 英文/简写 | 标准角度 |
| :---: | :---: | :---: | :---: |
| `0` | 向右 | `right` | `0°` |
| `1` | 右上 | `up_right` | `45°` |
| `2` | 向上 | `up` | `90°` |
| `3` | 左上 | `up_left` | `135°` |
| `4` | 向左 | `left` | `180°` |
| `5` | 左下 | `down_left` | `-135°` |
| `6` | 向下 | `down` | `-90°` |
| `7` | 右下 | `down_right` | `-45°` |

### 5.2 判定规则

计算模型检出的实际方向角与预设方向角的最小圆周夹角（`0° ~ 180°`），默认阈值 `DEFAULT_ANGLE_TOLERANCE_DEG = 20.0°`：
- 偏差 `<= 20°`：判定为 **正 / 正常（`true`）**
- 偏差 `> 20°` 或未检出箭头：判定为 **负 / 安装缺陷（`false`）**

### 5.3 标签参数（`label_path`）支持的写法

1. **直接传方向字符串**：如 `"向上"`、`"向下"`、`"2"`、`"up"`
2. **单行标签 `.txt`**：文件内容为一个方向，如 `向下` 或 `6`
3. **多行映射 `.txt`（适合批量测试）**：每行写 `文件名 方向` 或 `文件名,方向`，例如：
   ```text
   1.jpg 向上
   2.jpg 向下
   10.jpg 7
   ```
4. **YOLO 11 列关键点标注 `.txt`**：`cls cx cy w h tail_x tail_y tail_conf head_x head_y head_conf`
5. **标签文件夹路径**：自动按图片主文件名匹配 `标签目录/<图片名>.txt`

---

## 6. 独立编译与运行测试

```powershell
# 1. 配置并编译（将 OpenCV_DIR 替换为本机 OpenCV 的 cmake 目录）
cmake -B build -DOpenCV_DIR="你的OpenCV路径/cmake"
cmake --build build --config Release

# 2. 运行示例程序（路径在 test.cpp 中修改）
.\build\Release\test_app.exe

# 3. 运行命令行工具（通过命令行传入图片路径和标签路径）
.\build\Release\arrow_direction_cli.exe "<图片或文件夹路径>" "<标签路径>"
```

---

## 7. 常见问题

1. **Windows 下运行 `.exe` 没有任何输出就直接退出（退出码 `-1073741515` / `0xC0000135`）**
   - 原因：运行时找不到 OpenCV 的 `.dll` 文件。
   - 解决：将 OpenCV 的 `bin` 目录加入系统环境变量 `PATH`（或在运行前激活对应的 Conda 环境），或者将所需的 OpenCV `.dll` 复制到 `.exe` 同级目录下。
2. **换到别的电脑上提示模型加载失败**
   - 原因：`include/arrow_direction.h` 中的 `DEFAULT_MODEL_PATH` 默认为开发机绝对路径。
   - 解决：调用 `checkArrowDirection` / `checkArrowDirectionBatch` 时显式传入第 3 个参数 `model_path`（指向实际的 `arrow_model.onnx` 路径），或将 `DEFAULT_MODEL_PATH` 修改为目标环境的路径。
