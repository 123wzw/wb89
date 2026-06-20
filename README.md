# AI 人脸表情替换服务

基于 FastAPI + ONNX Runtime 的人脸表情替换 AI 服务。

## 功能特性

- 🎯 **人脸对齐**：使用 MediaPipe 检测 478 个人脸关键点，自动对齐人脸
- 🔄 **表情迁移**：将源图片的表情替换到目标图片上
- ⚡ **高效推理**：使用 ONNX Runtime 进行高性能推理，支持 GPU 加速
- 🖼️ **图片预处理**：自动完成对齐、缩放、均值归一化
- 🌐 **Web 测试界面**：支持拖拽上传的简洁测试页面
- 📦 **无模型兼容**：即使没有预训练模型，也能以模拟模式运行

## 项目结构

```
wb89/
├── app/
│   ├── __init__.py          # 包初始化
│   ├── main.py              # FastAPI 主服务
│   ├── preprocess.py        # 图片预处理模块
│   └── inference.py         # ONNX 推理模块
├── static/
│   └── index.html           # Web 测试页面
├── models/                  # ONNX 模型存放目录
├── requirements.txt         # Python 依赖
├── run.py                   # 启动脚本
└── README.md                # 项目说明
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. （可选）放置预训练模型

将你的 ONNX 格式表情替换模型放入 `models/` 目录，文件名以 `.onnx` 结尾。

如果没有模型，服务会自动进入**模拟模式**，使用简单的图像融合进行演示。

### 3. 启动服务

```bash
python run.py
```

或使用 uvicorn 直接启动：

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. 访问服务

- **Web 测试页面**：http://localhost:8000/static/index.html
- **API 文档**：http://localhost:8000/docs
- **健康检查**：http://localhost:8000/health

## API 接口

### POST /swap

直接返回融合后的图片（PNG 格式）。

**请求参数：**
- `target_image`: 目标图片文件（multipart/form-data）
- `source_image`: 源图片文件（multipart/form-data）

**响应：**
- Content-Type: `image/png`
- 响应头 `X-Mock-Mode`: `true` 或 `false`，表示是否为模拟模式

### POST /swap-json

返回 JSON 格式的详细结果，包含 base64 编码的图片。

**请求参数：**
- `target_image`: 目标图片文件
- `source_image`: 源图片文件

**响应示例：**
```json
{
    "success": true,
    "mock_mode": false,
    "result": "data:image/png;base64,...",
    "target_aligned": "data:image/png;base64,...",
    "source_aligned": "data:image/png;base64,...",
    "target_landmarks_detected": true,
    "source_landmarks_detected": true
}
```

### GET /health

健康检查接口。

**响应示例：**
```json
{
    "status": "healthy",
    "model_loaded": true,
    "mock_mode": false,
    "input_shape": [1, 3, 256, 256]
}
```

## 模型要求

### 输入
- 两张人脸图片（目标图 + 源图）
- 尺寸：256x256
- 格式：RGB
- 归一化：`(x / 255 - 0.5) / 0.5`，范围 [-1, 1]
- 张量格式：`[batch, channels, height, width]`

### 输出
- 融合后的人脸图片
- 尺寸：256x256
- 格式：RGB
- 张量格式：`[batch, channels, height, width]`

### 模型输入名称
- 双输入模型：第一个输入为目标图，第二个为源图
- 单输入模型：通道维度拼接，`[batch, 6, height, width]`

## 技术栈

- **FastAPI**: 高性能 Web 框架
- **ONNX Runtime**: 跨平台推理引擎
- **MediaPipe**: 人脸关键点检测
- **OpenCV**: 图像处理
- **NumPy**: 数值计算
- **Pillow**: 图像编解码

## 图像处理流程

1. **人脸检测**：使用 MediaPipe FaceMesh 检测 478 个关键点
2. **人脸对齐**：基于眼睛、鼻子、嘴角关键点进行仿射变换对齐
3. **图像缩放**：统一调整为 256x256
4. **均值归一化**：`(x / 255 - mean) / std`，其中 mean=std=0.5
5. **模型推理**：通过 ONNX Runtime 执行表情融合
6. **后处理**：
   - 反归一化
   - 逆变换映射回原图
   - 高斯模糊边缘融合
   - Poisson Blending 平滑过渡

## 常见问题

### Q: 服务启动时提示 "No ONNX model found" 是什么意思？
A: 这表示 `models/` 目录下没有找到 `.onnx` 模型文件。服务会自动进入模拟模式，使用简单的图像加权融合进行演示。

### Q: 如何启用 GPU 加速？
A: 修改 `app/main.py` 中的 `get_model(model_dir="models", use_gpu=False)`，将 `use_gpu` 改为 `True`。需要安装 GPU 版本的 ONNX Runtime。

### Q: 支持哪些图片格式？
A: 支持 JPG、PNG、BMP 等常见图片格式。

### Q: 人脸检测失败怎么办？
A: 请确保图片中包含清晰的正面人脸，光线充足，人脸不要被遮挡。

## License

MIT License
