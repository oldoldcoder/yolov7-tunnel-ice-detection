#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据准备脚本
用于处理隧道结冰检测数据集，包括数据分割、格式转换等
"""

import os
import shutil
import random
import yaml
from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import json
from tqdm import tqdm

class DataPreparator:
    def __init__(self, config_path="config/config.yaml"):
        """初始化数据准备器"""
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.data_dir = Path("data")
        self.images_dir = self.data_dir / "images"
        self.labels_dir = self.data_dir / "labels"
        
        # 创建目录结构
        self.create_directories()
    
    def create_directories(self):
        """创建必要的目录结构"""
        dirs = [
            self.data_dir,
            self.images_dir / "train",
            self.images_dir / "val", 
            self.images_dir / "test",
            self.labels_dir / "train",
            self.labels_dir / "val",
            self.labels_dir / "test"
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"创建目录: {dir_path}")
    
    def split_dataset(self, source_images_dir, source_labels_dir=None, 
                     train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, random_seed=42):
        """
        分割数据集为训练集、验证集和测试集
        
        Args:
            source_images_dir: 源图片目录
            source_labels_dir: 源标签目录（可选）
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            random_seed: 随机种子
        """
        random.seed(random_seed)
        
        # 获取所有图片文件
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(Path(source_images_dir).glob(f"*{ext}"))
            image_files.extend(Path(source_images_dir).glob(f"*{ext.upper()}"))
        
        print(f"找到 {len(image_files)} 张图片")
        
        # 分割数据集
        train_files, temp_files = train_test_split(
            image_files, test_size=(val_ratio + test_ratio), random_state=random_seed
        )
        val_files, test_files = train_test_split(
            temp_files, test_size=test_ratio/(val_ratio + test_ratio), random_state=random_seed
        )
        
        # 复制文件到对应目录
        self._copy_files(train_files, "train", source_labels_dir)
        self._copy_files(val_files, "val", source_labels_dir)
        self._copy_files(test_files, "test", source_labels_dir)
        
        print(f"数据集分割完成:")
        print(f"  训练集: {len(train_files)} 张")
        print(f"  验证集: {len(val_files)} 张")
        print(f"  测试集: {len(test_files)} 张")
    
    def _copy_files(self, files, split_name, source_labels_dir=None):
        """复制文件到指定分割目录"""
        for img_file in tqdm(files, desc=f"复制{split_name}集"):
            # 复制图片
            dst_img = self.images_dir / split_name / img_file.name
            shutil.copy2(img_file, dst_img)
            
            # 复制标签（如果存在）
            if source_labels_dir:
                label_file = Path(source_labels_dir) / (img_file.stem + '.txt')
                if label_file.exists():
                    dst_label = self.labels_dir / split_name / label_file.name
                    shutil.copy2(label_file, dst_label)
    
    def create_yolo_labels(self, annotation_file, class_mapping=None):
        """
        从标注文件创建YOLO格式的标签文件
        
        Args:
            annotation_file: 标注文件路径（支持COCO、VOC等格式）
            class_mapping: 类别映射字典
        """
        if class_mapping is None:
            class_mapping = {'ice': 0}  # 默认只有结冰一个类别
        
        # 这里需要根据具体的标注格式来实现
        # 示例：假设annotation_file是COCO格式的JSON文件
        if annotation_file.endswith('.json'):
            self._convert_coco_to_yolo(annotation_file, class_mapping)
        elif annotation_file.endswith('.xml'):
            self._convert_voc_to_yolo(annotation_file, class_mapping)
    
    def _convert_coco_to_yolo(self, coco_file, class_mapping):
        """将COCO格式转换为YOLO格式"""
        with open(coco_file, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
        
        # 创建图片ID到文件名的映射
        images = {img['id']: img for img in coco_data['images']}
        
        # 创建类别ID映射
        categories = {cat['id']: cat['name'] for cat in coco_data['categories']}
        
        # 处理每个标注
        for ann in tqdm(coco_data['annotations'], desc="转换COCO标注"):
            img_id = ann['image_id']
            if img_id not in images:
                continue
                
            img_info = images[img_id]
            img_width = img_info['width']
            img_height = img_info['height']
            
            # 获取类别名称
            cat_id = ann['category_id']
            if cat_id not in categories:
                continue
            cat_name = categories[cat_id]
            
            if cat_name not in class_mapping:
                continue
            
            class_id = class_mapping[cat_name]
            
            # 转换边界框格式
            bbox = ann['bbox']  # [x, y, width, height]
            x, y, w, h = bbox
            
            # 转换为YOLO格式 (center_x, center_y, width, height) 归一化
            center_x = (x + w / 2) / img_width
            center_y = (y + h / 2) / img_height
            norm_w = w / img_width
            norm_h = h / img_height
            
            # 保存标签文件
            img_name = Path(img_info['file_name']).stem
            label_file = self.labels_dir / "train" / f"{img_name}.txt"
            
            with open(label_file, 'a', encoding='utf-8') as f:
                f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {norm_w:.6f} {norm_h:.6f}\n")
    
    def _convert_voc_to_yolo(self, voc_file, class_mapping):
        """将VOC格式转换为YOLO格式"""
        # 这里需要实现VOC到YOLO的转换
        # 由于VOC是XML格式，需要使用xml.etree.ElementTree来解析
        pass
    
    def create_dataset_yaml(self):
        """创建数据集配置文件"""
        dataset_config = {
            'path': str(self.data_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': self.config['nc'],
            'names': self.config['names']
        }
        
        with open('dataset.yaml', 'w', encoding='utf-8') as f:
            yaml.dump(dataset_config, f, default_flow_style=False, allow_unicode=True)
        
        print("数据集配置文件已创建: dataset.yaml")
    
    def visualize_dataset(self, split='train', num_samples=5):
        """可视化数据集样本"""
        import matplotlib.pyplot as plt
        
        images_dir = self.images_dir / split
        labels_dir = self.labels_dir / split
        
        image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
        sample_files = random.sample(image_files, min(num_samples, len(image_files)))
        
        fig, axes = plt.subplots(1, len(sample_files), figsize=(15, 3))
        if len(sample_files) == 1:
            axes = [axes]
        
        for i, img_file in enumerate(sample_files):
            # 读取图片
            img = cv2.imread(str(img_file))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 读取标签
            label_file = labels_dir / (img_file.stem + '.txt')
            if label_file.exists():
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                
                h, w = img.shape[:2]
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id, x, y, w_norm, h_norm = map(float, parts)
                        
                        # 转换回像素坐标
                        x1 = int((x - w_norm/2) * w)
                        y1 = int((y - h_norm/2) * h)
                        x2 = int((x + w_norm/2) * w)
                        y2 = int((y + h_norm/2) * h)
                        
                        # 绘制边界框
                        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        cv2.putText(img, f'Ice', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            
            axes[i].imshow(img)
            axes[i].set_title(f'{split}: {img_file.name}')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'dataset_visualization_{split}.png', dpi=150, bbox_inches='tight')
        plt.show()
        print(f"数据集可视化已保存: dataset_visualization_{split}.png")

def main():
    """主函数"""
    print("开始准备隧道结冰检测数据集...")
    
    # 创建数据准备器
    preparator = DataPreparator()
    
    # 示例：如果有原始数据，可以这样分割
    # preparator.split_dataset(
    #     source_images_dir="raw_data/images",
    #     source_labels_dir="raw_data/labels",
    #     train_ratio=0.7,
    #     val_ratio=0.2,
    #     test_ratio=0.1
    # )
    
    # 创建数据集配置文件
    preparator.create_dataset_yaml()
    
    print("数据准备完成！")
    print("\n目录结构:")
    print("data/")
    print("├── images/")
    print("│   ├── train/")
    print("│   ├── val/")
    print("│   └── test/")
    print("└── labels/")
    print("    ├── train/")
    print("    ├── val/")
    print("    └── test/")

if __name__ == "__main__":
    main()
