# 🧊 YOLOv7 隧道结冰检测系统

基于YOLOv7的隧道结冰检测系统，专门用于检测隧道管道中的结冰情况。

## 🎯 功能特点

- 🎯 **高精度检测**：基于YOLOv7算法，检测精度高
- 🚀 **实时推理**：支持实时视频流检测
- 📊 **数据可视化**：提供检测结果的可视化展示
- 🔧 **易于使用**：提供简单的命令行接口
- 📈 **模型评估**：包含完整的模型评估工具
- 🏷️ **半自动标注**：提供半自动标注工具，减少标注工作量

## 📁 项目结构

```
yolov7-tunnel-ice-detection/
├── data/                          # 数据目录
│   ├── images/                    # 图像文件
│   │   ├── train/                 # 训练集
│   │   ├── val/                   # 验证集
│   │   └── test/                  # 测试集
│   └── labels/                    # 标签文件
│       ├── train/                 # 训练标签
│       ├── val/                   # 验证标签
│       └── test/                  # 测试标签
├── src/                           # 源代码目录
│   ├── data_preparation.py        # 数据准备脚本
│   ├── train.py                   # 训练脚本
│   ├── detect.py                  # 推理脚本
│   ├── evaluate.py                # 评估脚本
│   ├── semi_auto_annotation.py    # 半自动标注工具
│   ├── utils.py                   # 工具函数
│   ├── run_demo.py                # 演示脚本
│   └── setup_yolov7.py            # YOLOv7环境设置
├── scripts/                       # 批处理脚本目录
│   ├── setup.bat                  # 环境设置脚本
│   ├── activate_venv.bat          # 激活虚拟环境
│   ├── prepare_data.bat           # 数据准备脚本
│   ├── train.bat                  # 训练脚本
│   ├── detect.bat                 # 推理脚本
│   ├── evaluate.bat               # 评估脚本
│   └── demo.bat                   # 演示脚本
├── config/                        # 配置文件目录
│   └── config.yaml                # 主配置文件
├── docs/                          # 文档目录
│   ├── README.md                  # 项目说明
│   └── USAGE_GUIDE.md             # 使用指南
├── runs/                          # 运行结果目录
│   ├── train/                     # 训练结果
│   ├── detect/                    # 检测结果
│   └── evaluate/                  # 评估结果
├── logs/                          # 日志文件目录
├── weights/                       # 模型权重目录
├── venv/                          # 虚拟环境目录
├── yolov7/                        # YOLOv7源码（自动下载）
├── requirements.txt               # Python依赖包
├── dataset.yaml                   # 数据集配置文件
└── start.bat                      # 主启动脚本
```

## 🚀 快速开始

### 方法1：使用主启动脚本（推荐）

双击运行 `start.bat`，然后按照菜单提示操作：

1. 选择 "1" 进行环境设置（首次使用）
2. 选择 "2" 激活虚拟环境
3. 选择 "3" 准备数据
4. 选择 "4" 开始训练
5. 选择 "5" 进行模型推理

### 方法2：使用命令行

#### 1. 环境设置（首次使用）
```cmd
scripts\setup.bat
```

#### 2. 激活虚拟环境
```cmd
scripts\activate_venv.bat
```

#### 3. 准备数据
```cmd
scripts\prepare_data.bat
```

#### 4. 开始训练
```cmd
scripts\train.bat
```

#### 5. 模型推理
```cmd
scripts\detect.bat data\images\test\sample.jpg
```

## 📊 数据格式要求

### 图像格式
- 支持格式：JPG, PNG, BMP, TIFF
- 建议尺寸：640x640 或更大
- 内容：隧道环境图像，包含管道结构

### 标签格式
每个图像对应一个同名的.txt标签文件，内容格式：
```
class_id x_center y_center width height
```

示例：
```
0 0.5 0.3 0.2 0.1
0 0.3 0.4 0.15 0.08
```

其中：
- `0`: 结冰类别ID
- `0.5 0.3`: 边界框中心点（归一化坐标）
- `0.2 0.1`: 边界框宽高（归一化坐标）

## 🏷️ 半自动标注工具

为了减少标注工作量，我们提供了半自动标注工具：

```python
from src.semi_auto_annotation import SemiAutoAnnotator

# 创建标注器
annotator = SemiAutoAnnotator()

# 批量标注
annotator.batch_annotation("your_image_directory")
```

**功能特点：**
- ✅ 自动检测可能的结冰区域
- ✅ 手动确认和调整
- ✅ 批量处理图像
- ✅ 支持YOLO格式输出

## ⚙️ 配置说明

### 训练配置
在 `config/config.yaml` 中调整参数：

```yaml
# 训练参数
train:
  epochs: 100          # 训练轮数
  batch_size: 16       # 批次大小
  learning_rate: 0.01  # 学习率

# 数据增强
augmentation:
  hsv_h: 0.015         # 色调变化
  hsv_s: 0.7           # 饱和度变化
  hsv_v: 0.4           # 明度变化
  fliplr: 0.5          # 左右翻转概率
  mosaic: 1.0          # 马赛克增强概率
```

### 推理配置
```yaml
# 推理参数
inference:
  conf_threshold: 0.25  # 置信度阈值
  iou_threshold: 0.45   # IoU阈值
  max_det: 1000        # 最大检测数量
```

## 🔧 虚拟环境管理

### 激活虚拟环境
```cmd
scripts\activate_venv.bat
```

### 退出虚拟环境
```cmd
deactivate
```

### 重新创建虚拟环境
删除 `venv` 目录，然后重新运行 `scripts\setup.bat`

## 📈 性能指标

训练完成后，您将获得以下性能指标：

- **mAP@0.5**: 在IoU=0.5时的平均精度
- **mAP@0.75**: 在IoU=0.75时的平均精度
- **mAP@0.5:0.95**: 在IoU=0.5-0.95时的平均精度
- **Precision**: 精确率
- **Recall**: 召回率
- **F1-Score**: F1分数

## 📁 输出文件说明

### 训练输出
- `runs/train/tunnel_ice_detection/weights/best.pt`: 最佳模型权重
- `runs/train/tunnel_ice_detection/weights/last.pt`: 最后一轮权重
- `runs/train/tunnel_ice_detection/results.png`: 训练曲线图

### 检测输出
- `runs/detect/result_*.jpg`: 带检测框的结果图像
- `runs/detect/result_*.txt`: 检测结果文本文件

### 评估输出
- `runs/evaluate/evaluation_results.json`: 评估结果JSON文件
- `runs/evaluate/confusion_matrix.png`: 混淆矩阵图

## ❓ 常见问题

### Q: 如何提高检测精度？
A: 
1. 增加训练数据量
2. 提高数据标注质量
3. 增加训练轮数
4. 调整数据增强参数

### Q: 训练速度太慢？
A:
1. 使用GPU训练
2. 增加batch_size
3. 减少输入图像尺寸

### Q: 如何调整检测阈值？
A: 修改 `config/config.yaml` 中的推理参数

### Q: 虚拟环境相关问题？
A: 
1. 确保Python已正确安装
2. 检查网络连接（安装依赖时需要）
3. 如果出现问题，删除venv目录重新创建

## 📞 技术支持

如遇到问题，请：
1. 查看日志文件：`logs/` 目录
2. 检查配置文件：`config/config.yaml`
3. 确认数据格式正确
4. 查看详细使用指南：`docs/USAGE_GUIDE.md`

## 📄 许可证

本项目采用 MIT 许可证。

## 🙏 致谢

感谢以下开源项目：
- [YOLOv7](https://github.com/WongKinYiu/yolov7) - 目标检测模型
- [OpenCV](https://opencv.org/) - 计算机视觉库
- [PyTorch](https://pytorch.org/) - 深度学习框架