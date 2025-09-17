# 使用指南

## 快速开始（Windows）

### 1. 环境设置
双击运行 `setup.bat` 或在命令行中执行：
```cmd
setup.bat
```

### 2. 准备数据
1. 将您的隧道结冰图像放入 `data/images/` 目录
2. 创建对应的YOLO格式标签文件放入 `data/labels/` 目录
3. 运行数据准备脚本：
```cmd
python data_preparation.py
```

### 3. 开始训练
双击运行 `train.bat` 或在命令行中执行：
```cmd
train.bat
```

### 4. 模型推理
双击运行 `detect.bat` 或在命令行中执行：
```cmd
detect.bat data/images/test/sample.jpg
```

## 详细使用说明

### 数据准备

#### 图像要求
- 格式：JPG, PNG, BMP, TIFF
- 建议尺寸：640x640 或更大
- 内容：隧道环境图像，包含管道结构

#### 标签格式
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

### 训练配置

在 `config.yaml` 中调整参数：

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

### 推理参数

在 `config.yaml` 中调整推理参数：

```yaml
# 推理参数
inference:
  conf_threshold: 0.25  # 置信度阈值
  iou_threshold: 0.45   # IoU阈值
  max_det: 1000        # 最大检测数量
```

## 命令行使用

### 环境设置
```bash
python setup_yolov7.py
```

### 数据准备
```bash
python data_preparation.py
```

### 训练模型
```bash
python train.py --data dataset.yaml --img 640 --batch-size 16 --epochs 100
```

### 模型推理
```bash
# 单张图像
python detect.py --weights runs/train/tunnel_ice_detection/weights/best.pt --source data/images/test/sample.jpg

# 批量检测
python detect.py --weights runs/train/tunnel_ice_detection/weights/best.pt --source data/images/test/
```

### 模型评估
```bash
python evaluate.py --weights runs/train/tunnel_ice_detection/weights/best.pt --test-images data/images/test --test-labels data/labels/test
```

## 演示功能

### 查看项目信息
```bash
python run_demo.py --demo info
```

### 检测演示
```bash
python run_demo.py --demo detection --weights runs/train/tunnel_ice_detection/weights/best.pt
```

### 训练演示
```bash
python run_demo.py --demo training
```

## 常见问题

### Q: 训练时显存不足怎么办？
A: 减少batch_size，例如改为8或4：
```bash
python train.py --batch-size 8
```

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
A: 修改 `config.yaml` 中的推理参数：
```yaml
inference:
  conf_threshold: 0.3  # 提高置信度阈值
  iou_threshold: 0.5   # 提高IoU阈值
```

## 输出文件说明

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

## 技术支持

如遇到问题，请：
1. 查看日志文件：`logs/` 目录
2. 检查配置文件：`config.yaml`
3. 确认数据格式正确
4. 查看README.md获取更多信息
