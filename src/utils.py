#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具函数模块
包含数据处理、可视化、文件操作等工具函数
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import json
import yaml
from typing import List, Dict, Tuple, Optional
import logging

def setup_logging(log_level=logging.INFO):
    """设置日志"""
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def create_directory_structure(base_dir="data"):
    """创建标准目录结构"""
    directories = [
        f"{base_dir}/images/train",
        f"{base_dir}/images/val",
        f"{base_dir}/images/test",
        f"{base_dir}/labels/train",
        f"{base_dir}/labels/val",
        f"{base_dir}/labels/test",
        "runs/train",
        "runs/detect",
        "runs/evaluate",
        "logs",
        "weights"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"创建目录: {directory}")

def load_image(image_path: str) -> np.ndarray:
    """加载图像"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图像文件不存在: {image_path}")
    
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def save_image(image: np.ndarray, output_path: str):
    """保存图像"""
    # 确保输出目录存在
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    # 转换颜色空间
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_bgr = image
    
    cv2.imwrite(output_path, image_bgr)

def load_yolo_labels(label_path: str) -> List[Dict]:
    """加载YOLO格式标签"""
    labels = []
    
    if not os.path.exists(label_path):
        return labels
    
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                class_id, x_center, y_center, width, height = map(float, parts)
                labels.append({
                    'class_id': int(class_id),
                    'x_center': x_center,
                    'y_center': y_center,
                    'width': width,
                    'height': height
                })
    
    return labels

def save_yolo_labels(labels: List[Dict], label_path: str):
    """保存YOLO格式标签"""
    Path(label_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(label_path, 'w') as f:
        for label in labels:
            f.write(f"{label['class_id']} {label['x_center']:.6f} {label['y_center']:.6f} "
                   f"{label['width']:.6f} {label['height']:.6f}\n")

def yolo_to_bbox(yolo_label: Dict, image_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    """将YOLO格式转换为边界框坐标"""
    h, w = image_shape
    x_center, y_center = yolo_label['x_center'], yolo_label['y_center']
    width, height = yolo_label['width'], yolo_label['height']
    
    # 转换为像素坐标
    x1 = int((x_center - width/2) * w)
    y1 = int((y_center - height/2) * h)
    x2 = int((x_center + width/2) * w)
    y2 = int((y_center + height/2) * h)
    
    return x1, y1, x2, y2

def bbox_to_yolo(bbox: Tuple[int, int, int, int], image_shape: Tuple[int, int]) -> Dict:
    """将边界框坐标转换为YOLO格式"""
    h, w = image_shape
    x1, y1, x2, y2 = bbox
    
    # 转换为YOLO格式
    x_center = (x1 + x2) / 2 / w
    y_center = (y1 + y2) / 2 / h
    width = (x2 - x1) / w
    height = (y2 - y1) / h
    
    return {
        'x_center': x_center,
        'y_center': y_center,
        'width': width,
        'height': height
    }

def visualize_detections(image: np.ndarray, 
                        detections: List[Dict], 
                        class_names: List[str] = None,
                        confidence_threshold: float = 0.0,
                        save_path: Optional[str] = None) -> np.ndarray:
    """
    可视化检测结果
    
    Args:
        image: 输入图像
        detections: 检测结果列表
        class_names: 类别名称列表
        confidence_threshold: 置信度阈值
        save_path: 保存路径（可选）
    
    Returns:
        annotated_image: 标注后的图像
    """
    annotated_image = image.copy()
    
    # 定义颜色
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
              (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0)]
    
    for i, detection in enumerate(detections):
        if detection.get('confidence', 0) < confidence_threshold:
            continue
        
        # 获取边界框坐标
        if 'bbox' in detection:
            x1, y1, x2, y2 = detection['bbox']
        else:
            # 从YOLO格式转换
            yolo_label = detection
            x1, y1, x2, y2 = yolo_to_bbox(yolo_label, image.shape[:2])
        
        # 获取类别信息
        class_id = detection.get('class_id', 0)
        class_name = class_names[class_id] if class_names and class_id < len(class_names) else f'Class {class_id}'
        confidence = detection.get('confidence', 1.0)
        
        # 选择颜色
        color = colors[class_id % len(colors)]
        
        # 绘制边界框
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
        
        # 绘制标签
        label = f'{class_name}: {confidence:.2f}'
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        
        # 绘制标签背景
        cv2.rectangle(annotated_image, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        # 绘制标签文字
        cv2.putText(annotated_image, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    # 保存图像
    if save_path:
        save_image(annotated_image, save_path)
    
    return annotated_image

def create_annotation_tool_config():
    """创建标注工具配置文件"""
    config = {
        'categories': [
            {
                'id': 0,
                'name': 'ice',
                'supercategory': 'object'
            }
        ],
        'info': {
            'description': 'Tunnel Ice Detection Dataset',
            'version': '1.0',
            'year': 2024
        }
    }
    
    with open('annotation_config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    print("标注工具配置文件已创建: annotation_config.json")

def calculate_dataset_statistics(data_dir: str) -> Dict:
    """计算数据集统计信息"""
    data_dir = Path(data_dir)
    
    stats = {
        'total_images': 0,
        'total_annotations': 0,
        'class_counts': {},
        'image_sizes': [],
        'split_counts': {}
    }
    
    # 遍历各个分割
    for split in ['train', 'val', 'test']:
        images_dir = data_dir / 'images' / split
        labels_dir = data_dir / 'labels' / split
        
        if not images_dir.exists():
            continue
        
        split_images = 0
        split_annotations = 0
        
        # 统计图像
        for img_file in images_dir.glob('*.jpg'):
            split_images += 1
            
            # 获取图像尺寸
            img = cv2.imread(str(img_file))
            if img is not None:
                h, w = img.shape[:2]
                stats['image_sizes'].append((w, h))
            
            # 统计标注
            label_file = labels_dir / (img_file.stem + '.txt')
            if label_file.exists():
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            class_id = int(parts[0])
                            split_annotations += 1
                            stats['class_counts'][class_id] = stats['class_counts'].get(class_id, 0) + 1
        
        stats['split_counts'][split] = {
            'images': split_images,
            'annotations': split_annotations
        }
        stats['total_images'] += split_images
        stats['total_annotations'] += split_annotations
    
    return stats

def plot_dataset_statistics(stats: Dict, save_path: Optional[str] = None):
    """绘制数据集统计图表"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 分割分布
    splits = list(stats['split_counts'].keys())
    split_images = [stats['split_counts'][split]['images'] for split in splits]
    
    axes[0, 0].bar(splits, split_images)
    axes[0, 0].set_title('Images per Split')
    axes[0, 0].set_ylabel('Number of Images')
    
    # 2. 类别分布
    if stats['class_counts']:
        classes = list(stats['class_counts'].keys())
        class_counts = list(stats['class_counts'].values())
        
        axes[0, 1].bar(classes, class_counts)
        axes[0, 1].set_title('Annotations per Class')
        axes[0, 1].set_xlabel('Class ID')
        axes[0, 1].set_ylabel('Number of Annotations')
    
    # 3. 图像尺寸分布
    if stats['image_sizes']:
        widths, heights = zip(*stats['image_sizes'])
        axes[1, 0].scatter(widths, heights, alpha=0.6)
        axes[1, 0].set_title('Image Size Distribution')
        axes[1, 0].set_xlabel('Width (pixels)')
        axes[1, 0].set_ylabel('Height (pixels)')
    
    # 4. 标注数量分布
    annotation_counts = []
    for split in splits:
        annotation_counts.append(stats['split_counts'][split]['annotations'])
    
    axes[1, 1].bar(splits, annotation_counts)
    axes[1, 1].set_title('Annotations per Split')
    axes[1, 1].set_ylabel('Number of Annotations')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"统计图表已保存到: {save_path}")
    
    plt.show()

def create_sample_annotations():
    """创建示例标注文件"""
    # 创建示例图像和标注
    sample_dir = Path("samples")
    sample_dir.mkdir(exist_ok=True)
    
    # 创建示例图像（白色背景）
    img = np.ones((480, 640, 3), dtype=np.uint8) * 255
    
    # 添加一些示例内容
    cv2.putText(img, "Sample Tunnel Image", (50, 50), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(img, "Place your tunnel images here", (50, 100), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
    
    # 保存示例图像
    cv2.imwrite(str(sample_dir / "sample_tunnel.jpg"), img)
    
    # 创建示例标注文件
    sample_labels = [
        {'class_id': 0, 'x_center': 0.5, 'y_center': 0.3, 'width': 0.2, 'height': 0.1},
        {'class_id': 0, 'x_center': 0.3, 'y_center': 0.4, 'width': 0.15, 'height': 0.08}
    ]
    
    save_yolo_labels(sample_labels, str(sample_dir / "sample_tunnel.txt"))
    
    print("示例文件已创建在 samples/ 目录")
    print("请参考这些文件格式来准备您的数据")

def main():
    """主函数"""
    logger = setup_logging()
    
    logger.info("开始设置工具环境...")
    
    # 创建目录结构
    create_directory_structure()
    
    # 创建标注工具配置
    create_annotation_tool_config()
    
    # 创建示例文件
    create_sample_annotations()
    
    logger.info("工具环境设置完成！")

if __name__ == "__main__":
    main()
