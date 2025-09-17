# YOLOv7 隧道结冰检测项目

基于YOLOv7的隧道结冰检测系统，专门用于检测隧道管道中的结冰情况。

## 项目特点

- 🚇 专门针对隧道环境优化
- 🧊 高精度结冰检测
- 📊 完整的数据处理和评估流程
- 🎯 易于使用的训练和推理接口
- 📈 详细的性能指标和可视化

## 项目结构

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
├── yolov7/                        # YOLOv7源码（自动下载）
├── runs/                          # 运行结果
│   ├── train/                     # 训练结果
│   ├── detect/                    # 检测结果
│   └── evaluate/                  # 评估结果
├── weights/                       # 模型权重
├── logs/                          # 日志文件
├── config.yaml                    # 配置文件
├── dataset.yaml                   # 数据集配置
├── requirements.txt               # 依赖包
├── setup_yolov7.py               # 环境设置脚本
├── data_preparation.py            # 数据准备脚本
├── train.py                      # 训练脚本
├── detect.py                     # 推理脚本
├── evaluate.py                   # 评估脚本
├── utils.py                      # 工具函数
└── README.md                     # 项目说明
```

## 快速开始

### 1. 环境设置

首先运行环境设置脚本，自动下载YOLOv7代码并安装依赖：

```bash
python setup_yolov7.py
```

### 2. 准备数据

将您的隧道结冰图像放入 `data/images/` 目录，并创建对应的YOLO格式标签文件放入 `data/labels/` 目录。

#### 数据格式要求

- **图像格式**: JPG, PNG, BMP, TIFF
- **标签格式**: YOLO格式 (.txt文件)
- **标签内容**: `class_id x_center y_center width height` (归一化坐标)

#### 示例标签文件格式

```
0 0.5 0.3 0.2 0.1
0 0.3 0.4 0.15 0.08
```

其中：
- `0`: 类别ID（结冰=0）
- `0.5 0.3`: 边界框中心点坐标（归一化）
- `0.2 0.1`: 边界框宽度和高度（归一化）

### 3. 数据预处理

运行数据准备脚本，自动分割数据集：

```bash
python data_preparation.py
```

### 4. 开始训练

```bash
python train.py --data dataset.yaml --img 640 --batch-size 16 --epochs 100
```

### 5. 模型推理

```bash
# 单张图像检测
python detect.py --weights runs/train/tunnel_ice_detection/weights/best.pt --source data/images/test/sample.jpg

# 批量检测
python detect.py --weights runs/train/tunnel_ice_detection/weights/best.pt --source data/images/test/
```

### 6. 模型评估

```bash
python evaluate.py --weights runs/train/tunnel_ice_detection/weights/best.pt --test-images data/images/test --test-labels data/labels/test
```

## 详细使用说明

### 数据准备

1. **收集数据**: 收集隧道环境的图像，确保包含各种结冰情况
2. **标注数据**: 使用标注工具（如LabelImg、CVAT等）标注结冰区域
3. **数据分割**: 使用 `data_preparation.py` 自动分割训练/验证/测试集

### 训练配置

在 `config.yaml` 中调整训练参数：

```yaml
# 训练配置
train:
  epochs: 100
  batch_size: 16
  learning_rate: 0.01
  momentum: 0.937
  weight_decay: 0.0005

# 数据增强配置
augmentation:
  hsv_h: 0.015
  hsv_s: 0.7
  hsv_v: 0.4
  degrees: 0.0
  translate: 0.1
  scale: 0.5
  fliplr: 0.5
  mosaic: 1.0
```

### 推理参数

在 `config.yaml` 中调整推理参数：

```yaml
# 推理配置
inference:
  conf_threshold: 0.25    # 置信度阈值
  iou_threshold: 0.45     # IoU阈值
  max_det: 1000          # 最大检测数量
  device: "cuda"         # 运行设备
```

## 性能指标

训练完成后，您将获得以下性能指标：

- **mAP@0.5**: 在IoU=0.5时的平均精度
- **mAP@0.75**: 在IoU=0.75时的平均精度
- **mAP@0.5:0.95**: 在IoU=0.5-0.95时的平均精度
- **Precision**: 精确率
- **Recall**: 召回率
- **F1-Score**: F1分数

## 可视化结果

项目提供多种可视化功能：

1. **训练过程可视化**: TensorBoard日志
2. **检测结果可视化**: 带边界框的图像
3. **数据集统计**: 数据分布图表
4. **性能曲线**: 训练损失和精度曲线

## 常见问题

### Q: 如何提高检测精度？

A: 
1. 增加训练数据量
2. 提高数据质量，确保标注准确
3. 调整数据增强参数
4. 增加训练轮数
5. 使用更大的模型（如yolov7x）

### Q: 训练速度太慢怎么办？

A:
1. 使用GPU训练
2. 增加batch_size
3. 减少输入图像尺寸
4. 使用混合精度训练

### Q: 如何处理类别不平衡？

A:
1. 使用加权损失函数
2. 数据增强时增加少数类别的样本
3. 使用focal loss

## 技术细节

### 模型架构
- 基于YOLOv7架构
- 针对小目标检测优化
- 支持多尺度检测

### 数据增强
- HSV颜色空间增强
- 几何变换（旋转、平移、缩放）
- 马赛克增强
- 混合增强

### 损失函数
- 分类损失：BCE Loss
- 回归损失：IoU Loss
- 置信度损失：BCE Loss

## 贡献指南

欢迎贡献代码！请遵循以下步骤：

1. Fork 项目
2. 创建特性分支
3. 提交更改
4. 推送到分支
5. 创建 Pull Request

## 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

## 联系方式

如有问题或建议，请通过以下方式联系：

- 创建 Issue
- 发送邮件
- 提交 Pull Request

## 致谢

感谢以下开源项目：

- [YOLOv7](https://github.com/WongKinYiu/yolov7) - 目标检测模型
- [OpenCV](https://opencv.org/) - 计算机视觉库
- [PyTorch](https://pytorch.org/) - 深度学习框架