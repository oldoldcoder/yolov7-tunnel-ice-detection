# 快速开始指南

## 🚀 首次使用

### 1. 环境设置
双击运行 `start.bat`，选择 "1" 进行环境设置。

或者使用命令行：
```cmd
scripts\setup.bat
```

### 2. 准备数据
1. 将隧道图像放入 `data/images/` 目录
2. 创建对应的YOLO格式标签文件放入 `data/labels/` 目录
3. 运行数据准备：
   - 双击 `start.bat`，选择 "3"
   - 或运行 `scripts\prepare_data.bat`

### 3. 开始训练
- 双击 `start.bat`，选择 "4"
- 或运行 `scripts\train.bat`

### 4. 模型推理
- 双击 `start.bat`，选择 "5"
- 或运行 `scripts\detect.bat data\images\test\sample.jpg`

## 📁 数据准备

### 图像要求
- 格式：JPG, PNG, BMP, TIFF
- 建议尺寸：640x640 或更大
- 内容：隧道环境图像，包含管道结构

### 标签格式
每个图像对应一个同名的.txt标签文件：

```
0 0.5 0.3 0.2 0.1
```

- `0`: 结冰类别ID
- `0.5 0.3`: 边界框中心点（归一化坐标）
- `0.2 0.1`: 边界框宽高（归一化坐标）

## 🔧 常用命令

### 激活虚拟环境
```cmd
scripts\activate_venv.bat
```

### 数据准备
```cmd
scripts\prepare_data.bat
```

### 开始训练
```cmd
scripts\train.bat
```

### 模型推理
```cmd
scripts\detect.bat data\images\test\sample.jpg
```

### 模型评估
```cmd
scripts\evaluate.bat
```

### 运行演示
```cmd
scripts\demo.bat
```

## ⚠️ 注意事项

1. **首次使用**：必须先运行环境设置
2. **虚拟环境**：每次使用前都需要激活虚拟环境
3. **数据格式**：确保标签文件格式正确
4. **GPU训练**：如果有GPU，会自动使用GPU训练
5. **路径问题**：所有路径都使用相对路径，不要移动文件

## 🆘 遇到问题？

1. 检查虚拟环境是否正确激活
2. 查看日志文件：`logs/` 目录
3. 确认数据格式正确
4. 重新运行环境设置

## 📞 获取帮助

- 查看详细文档：`docs/USAGE_GUIDE.md`
- 查看项目说明：`README.md`
- 检查配置文件：`config/config.yaml`
