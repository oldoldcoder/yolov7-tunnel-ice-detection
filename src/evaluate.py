#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv7 隧道结冰检测模型评估脚本
"""

import os
import sys
import yaml
import torch
import argparse
from pathlib import Path
import cv2
import numpy as np
import logging
from datetime import datetime
import json
from collections import defaultdict

# 添加YOLOv7路径到系统路径
sys.path.append('yolov7')

from yolov7.utils.general import set_logging, check_file, check_img_size, non_max_suppression, scale_coords
from yolov7.utils.torch_utils import select_device
from yolov7.utils.metrics import ap_per_class, ConfusionMatrix
from yolov7.utils.plots import plot_confusion_matrix

class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, weights_path, config_path="../config/config.yaml", device=''):
        """
        初始化评估器
        
        Args:
            weights_path: 模型权重文件路径
            config_path: 配置文件路径
            device: 运行设备
        """
        self.logger = self._setup_logging()
        
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 设置设备
        self.device = select_device(device)
        self.logger.info(f"使用设备: {self.device}")
        
        # 加载模型
        self.model = self._load_model(weights_path)
        
        # 设置检测参数
        self.conf_threshold = self.config['inference']['conf_threshold']
        self.iou_threshold = self.config['inference']['iou_threshold']
        self.max_det = self.config['inference']['max_det']
        
        # 类别信息
        self.class_names = self.config['names']
        self.nc = self.config['nc']
        
        self.logger.info("评估器初始化完成")
    
    def _setup_logging(self):
        """设置日志"""
        log_dir = Path("../logs")
        log_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"evaluation_{timestamp}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)
    
    def _load_model(self, weights_path):
        """加载YOLOv7模型"""
        try:
            if not os.path.exists(weights_path):
                raise FileNotFoundError(f"权重文件不存在: {weights_path}")
            
            model = torch.load(weights_path, map_location=self.device)['model']
            model.to(self.device).eval()
            
            self.logger.info(f"模型加载成功: {weights_path}")
            return model
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {str(e)}")
            raise
    
    def load_ground_truth(self, labels_dir, images_dir):
        """
        加载真实标签
        
        Args:
            labels_dir: 标签文件目录
            images_dir: 图像文件目录
            
        Returns:
            gt_data: 真实标签数据
        """
        labels_dir = Path(labels_dir)
        images_dir = Path(images_dir)
        
        gt_data = {}
        
        # 支持的图像格式
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        for label_file in labels_dir.glob('*.txt'):
            image_name = label_file.stem
            
            # 查找对应的图像文件
            image_file = None
            for ext in image_extensions:
                potential_image = images_dir / f"{image_name}{ext}"
                if potential_image.exists():
                    image_file = potential_image
                    break
                potential_image = images_dir / f"{image_name}{ext.upper()}"
                if potential_image.exists():
                    image_file = potential_image
                    break
            
            if image_file is None:
                self.logger.warning(f"未找到图像文件: {image_name}")
                continue
            
            # 读取图像尺寸
            image = cv2.imread(str(image_file))
            if image is None:
                self.logger.warning(f"无法读取图像: {image_file}")
                continue
            
            h, w = image.shape[:2]
            
            # 读取标签
            gt_boxes = []
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id, x_center, y_center, width, height = map(float, parts)
                        
                        # 转换为边界框格式
                        x1 = int((x_center - width/2) * w)
                        y1 = int((y_center - height/2) * h)
                        x2 = int((x_center + width/2) * w)
                        y2 = int((y_center + height/2) * h)
                        
                        gt_boxes.append({
                            'class_id': int(class_id),
                            'bbox': [x1, y1, x2, y2],
                            'confidence': 1.0
                        })
            
            gt_data[str(image_file)] = {
                'image_shape': (h, w),
                'boxes': gt_boxes
            }
        
        self.logger.info(f"加载了 {len(gt_data)} 个真实标签")
        return gt_data
    
    def preprocess_image(self, image_path, img_size=640):
        """预处理图像"""
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        h, w = image.shape[:2]
        
        # 调整尺寸
        processed_image = cv2.resize(image, (img_size, img_size))
        processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
        processed_image = processed_image.astype(np.float32) / 255.0
        
        # 转换为tensor
        processed_image = torch.from_numpy(processed_image).permute(2, 0, 1).unsqueeze(0)
        processed_image = processed_image.to(self.device)
        
        return processed_image, (h, w)
    
    def detect_image(self, image_path, img_size=640):
        """检测单张图像"""
        processed_image, original_shape = self.preprocess_image(image_path, img_size)
        
        with torch.no_grad():
            pred = self.model(processed_image)[0]
        
        # 非极大值抑制
        pred = non_max_suppression(
            pred, 
            self.conf_threshold, 
            self.iou_threshold, 
            max_det=self.max_det
        )[0]
        
        if pred is not None and len(pred):
            # 缩放坐标
            pred[:, :4] = scale_coords(
                (img_size, img_size), 
                pred[:, :4], 
                original_shape
            ).round()
            
            detections = []
            for *xyxy, conf, cls in pred:
                x1, y1, x2, y2 = map(int, xyxy)
                detections.append({
                    'class_id': int(cls),
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float(conf)
                })
            
            return detections
        
        return []
    
    def calculate_iou(self, box1, box2):
        """计算两个边界框的IoU"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # 计算交集
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # 计算并集
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def match_detections(self, gt_boxes, pred_boxes, iou_threshold=0.5):
        """匹配检测结果和真实标签"""
        matched_gt = set()
        matched_pred = set()
        matches = []
        
        for i, pred_box in enumerate(pred_boxes):
            best_iou = 0
            best_gt_idx = -1
            
            for j, gt_box in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                
                if pred_box['class_id'] != gt_box['class_id']:
                    continue
                
                iou = self.calculate_iou(pred_box['bbox'], gt_box['bbox'])
                if iou > best_iou and iou >= iou_threshold:
                    best_iou = iou
                    best_gt_idx = j
            
            if best_gt_idx != -1:
                matches.append({
                    'pred_idx': i,
                    'gt_idx': best_gt_idx,
                    'iou': best_iou
                })
                matched_gt.add(best_gt_idx)
                matched_pred.add(i)
        
        return matches, matched_gt, matched_pred
    
    def evaluate_dataset(self, test_images_dir, test_labels_dir, save_dir="runs/evaluate"):
        """
        评估整个测试数据集
        
        Args:
            test_images_dir: 测试图像目录
            test_labels_dir: 测试标签目录
            save_dir: 结果保存目录
        """
        self.logger.info("开始评估数据集...")
        
        # 加载真实标签
        gt_data = self.load_ground_truth(test_labels_dir, test_images_dir)
        
        # 初始化评估指标
        all_gt_boxes = []
        all_pred_boxes = []
        all_confidences = []
        all_class_ids = []
        
        # 逐图像评估
        for image_path, gt_info in gt_data.items():
            self.logger.info(f"评估图像: {Path(image_path).name}")
            
            # 检测图像
            pred_boxes = self.detect_image(image_path)
            
            # 收集数据用于计算mAP
            for gt_box in gt_info['boxes']:
                all_gt_boxes.append(gt_box)
            
            for pred_box in pred_boxes:
                all_pred_boxes.append(pred_box)
                all_confidences.append(pred_box['confidence'])
                all_class_ids.append(pred_box['class_id'])
        
        # 计算mAP
        if all_pred_boxes:
            # 转换为YOLOv7格式
            pred_tensor = torch.zeros(len(all_pred_boxes), 6)
            for i, (pred_box, conf, class_id) in enumerate(zip(all_pred_boxes, all_confidences, all_class_ids)):
                x1, y1, x2, y2 = pred_box['bbox']
                pred_tensor[i] = torch.tensor([x1, y1, x2, y2, conf, class_id])
            
            # 计算AP
            ap, ap_class = ap_per_class(
                pred_tensor, 
                torch.tensor(all_gt_boxes), 
                torch.tensor(all_class_ids),
                plot=False,
                save_dir=save_dir,
                names=self.class_names
            )
            
            # 计算mAP
            map50 = ap[:, 0].mean()
            map75 = ap[:, 5].mean()
            map = ap.mean()
            
            self.logger.info(f"mAP@0.5: {map50:.4f}")
            self.logger.info(f"mAP@0.75: {map75:.4f}")
            self.logger.info(f"mAP@0.5:0.95: {map:.4f}")
            
            # 保存结果
            results = {
                'mAP@0.5': float(map50),
                'mAP@0.75': float(map75),
                'mAP@0.5:0.95': float(map),
                'AP_per_class': {self.class_names[i]: float(ap[i, 0]) for i in range(len(self.class_names))},
                'total_images': len(gt_data),
                'total_detections': len(all_pred_boxes)
            }
            
            # 保存到文件
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            
            with open(save_dir / 'evaluation_results.json', 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"评估结果已保存到: {save_dir}")
            return results
        
        else:
            self.logger.warning("没有检测到任何目标")
            return None

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLOv7 隧道结冰检测模型评估')
    
    parser.add_argument('--weights', type=str, default='runs/train/tunnel_ice_detection/weights/best.pt', 
                       help='模型权重路径')
    parser.add_argument('--test-images', type=str, default='data/images/test', 
                       help='测试图像目录')
    parser.add_argument('--test-labels', type=str, default='data/labels/test', 
                       help='测试标签目录')
    parser.add_argument('--img-size', type=int, default=640, 
                       help='输入图像尺寸')
    parser.add_argument('--conf-thres', type=float, default=0.25, 
                       help='置信度阈值')
    parser.add_argument('--iou-thres', type=float, default=0.45, 
                       help='IoU阈值')
    parser.add_argument('--device', type=str, default='', 
                       help='运行设备')
    parser.add_argument('--save-dir', type=str, default='runs/evaluate', 
                       help='结果保存目录')
    parser.add_argument('--config', type=str, default='config.yaml', 
                       help='配置文件路径')
    
    return parser.parse_args()

def main():
    """主函数"""
    # 解析参数
    args = parse_args()
    
    # 创建评估器
    evaluator = ModelEvaluator(
        weights_path=args.weights,
        config_path=args.config,
        device=args.device
    )
    
    # 检查输入目录
    test_images_dir = Path(args.test_images)
    test_labels_dir = Path(args.test_labels)
    
    if not test_images_dir.exists():
        print(f"错误: 测试图像目录不存在: {test_images_dir}")
        return
    
    if not test_labels_dir.exists():
        print(f"错误: 测试标签目录不存在: {test_labels_dir}")
        return
    
    # 执行评估
    results = evaluator.evaluate_dataset(
        test_images_dir=test_images_dir,
        test_labels_dir=test_labels_dir,
        save_dir=args.save_dir
    )
    
    if results:
        print("\n=== 评估结果 ===")
        print(f"mAP@0.5: {results['mAP@0.5']:.4f}")
        print(f"mAP@0.75: {results['mAP@0.75']:.4f}")
        print(f"mAP@0.5:0.95: {results['mAP@0.5:0.95']:.4f}")
        print(f"测试图像数量: {results['total_images']}")
        print(f"检测数量: {results['total_detections']}")

if __name__ == "__main__":
    main()
