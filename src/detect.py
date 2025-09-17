#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv7 隧道结冰检测推理脚本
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

# 添加YOLOv7路径到系统路径
sys.path.append('yolov7')

from yolov7.detect import detect
from yolov7.utils.general import set_logging, check_file, check_img_size, non_max_suppression, scale_coords
from yolov7.utils.torch_utils import select_device
from yolov7.utils.plots import plot_one_box, colors

class TunnelIceDetector:
    """隧道结冰检测器"""
    
    def __init__(self, weights_path, config_path="../config/config.yaml", device=''):
        """
        初始化检测器
        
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
        
        # 类别名称
        self.class_names = self.config['names']
        self.nc = self.config['nc']
        
        self.logger.info("检测器初始化完成")
    
    def _setup_logging(self):
        """设置日志"""
        log_dir = Path("../logs")
        log_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"detection_{timestamp}.log"
        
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
            # 检查权重文件是否存在
            if not os.path.exists(weights_path):
                raise FileNotFoundError(f"权重文件不存在: {weights_path}")
            
            # 加载模型
            model = torch.load(weights_path, map_location=self.device)['model']
            model.to(self.device).eval()
            
            self.logger.info(f"模型加载成功: {weights_path}")
            return model
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {str(e)}")
            raise
    
    def preprocess_image(self, image_path, img_size=640):
        """
        预处理输入图像
        
        Args:
            image_path: 图像路径
            img_size: 输入图像尺寸
            
        Returns:
            processed_image: 预处理后的图像
            original_image: 原始图像
            image_info: 图像信息
        """
        # 读取图像
        original_image = cv2.imread(str(image_path))
        if original_image is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        # 获取原始图像尺寸
        h, w = original_image.shape[:2]
        
        # 调整图像尺寸
        processed_image = cv2.resize(original_image, (img_size, img_size))
        
        # 转换为RGB
        processed_image = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
        
        # 归一化
        processed_image = processed_image.astype(np.float32) / 255.0
        
        # 转换为tensor并添加batch维度
        processed_image = torch.from_numpy(processed_image).permute(2, 0, 1).unsqueeze(0)
        processed_image = processed_image.to(self.device)
        
        image_info = {
            'original_shape': (h, w),
            'processed_shape': (img_size, img_size),
            'scale': min(img_size / h, img_size / w)
        }
        
        return processed_image, original_image, image_info
    
    def detect_ice(self, image_path, save_result=True, save_dir="runs/detect"):
        """
        检测图像中的结冰
        
        Args:
            image_path: 图像路径
            save_result: 是否保存结果
            save_dir: 结果保存目录
            
        Returns:
            results: 检测结果
        """
        self.logger.info(f"开始检测图像: {image_path}")
        
        try:
            # 预处理图像
            processed_image, original_image, image_info = self.preprocess_image(image_path)
            
            # 模型推理
            with torch.no_grad():
                pred = self.model(processed_image)[0]
            
            # 非极大值抑制
            pred = non_max_suppression(
                pred, 
                self.conf_threshold, 
                self.iou_threshold, 
                max_det=self.max_det
            )[0]
            
            # 处理检测结果
            results = self._process_detections(pred, original_image, image_info)
            
            # 保存结果
            if save_result:
                self._save_results(image_path, original_image, results, save_dir)
            
            self.logger.info(f"检测完成，发现 {len(results['detections'])} 个结冰区域")
            return results
            
        except Exception as e:
            self.logger.error(f"检测过程中出现错误: {str(e)}")
            raise
    
    def _process_detections(self, pred, original_image, image_info):
        """处理检测结果"""
        detections = []
        
        if pred is not None and len(pred):
            # 将坐标缩放回原始图像尺寸
            pred[:, :4] = scale_coords(
                image_info['processed_shape'], 
                pred[:, :4], 
                image_info['original_shape']
            ).round()
            
            # 处理每个检测结果
            for *xyxy, conf, cls in pred:
                x1, y1, x2, y2 = map(int, xyxy)
                confidence = float(conf)
                class_id = int(cls)
                
                detection = {
                    'bbox': [x1, y1, x2, y2],
                    'confidence': confidence,
                    'class_id': class_id,
                    'class_name': self.class_names[class_id] if class_id < len(self.class_names) else 'unknown'
                }
                detections.append(detection)
        
        return {
            'detections': detections,
            'image_info': image_info,
            'total_detections': len(detections)
        }
    
    def _save_results(self, image_path, original_image, results, save_dir):
        """保存检测结果"""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建带检测框的图像
        result_image = original_image.copy()
        
        # 绘制检测框
        for detection in results['detections']:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            
            # 绘制边界框
            color = colors(detection['class_id'], True)
            plot_one_box(
                [x1, y1, x2, y2], 
                result_image, 
                label=f'{class_name} {confidence:.2f}',
                color=color,
                line_thickness=2
            )
        
        # 保存结果图像
        image_name = Path(image_path).name
        result_path = save_dir / f"result_{image_name}"
        cv2.imwrite(str(result_path), result_image)
        
        # 保存检测信息到文本文件
        txt_path = save_dir / f"result_{Path(image_path).stem}.txt"
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"Image: {image_path}\n")
            f.write(f"Total detections: {results['total_detections']}\n\n")
            
            for i, detection in enumerate(results['detections']):
                f.write(f"Detection {i+1}:\n")
                f.write(f"  Class: {detection['class_name']}\n")
                f.write(f"  Confidence: {detection['confidence']:.4f}\n")
                f.write(f"  BBox: {detection['bbox']}\n\n")
        
        self.logger.info(f"结果已保存到: {save_dir}")
    
    def detect_batch(self, image_dir, save_result=True, save_dir="runs/detect"):
        """
        批量检测图像
        
        Args:
            image_dir: 图像目录
            save_result: 是否保存结果
            save_dir: 结果保存目录
            
        Returns:
            all_results: 所有检测结果
        """
        image_dir = Path(image_dir)
        if not image_dir.exists():
            raise ValueError(f"图像目录不存在: {image_dir}")
        
        # 支持的图像格式
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(image_dir.glob(f"*{ext}"))
            image_files.extend(image_dir.glob(f"*{ext.upper()}"))
        
        self.logger.info(f"找到 {len(image_files)} 张图像")
        
        all_results = []
        for image_file in image_files:
            try:
                result = self.detect_ice(image_file, save_result, save_dir)
                all_results.append({
                    'image_path': str(image_file),
                    'result': result
                })
            except Exception as e:
                self.logger.error(f"处理图像 {image_file} 时出错: {str(e)}")
                continue
        
        self.logger.info(f"批量检测完成，成功处理 {len(all_results)} 张图像")
        return all_results

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLOv7 隧道结冰检测')
    
    parser.add_argument('--weights', type=str, default='runs/train/tunnel_ice_detection/weights/best.pt', 
                       help='模型权重路径')
    parser.add_argument('--source', type=str, default='data/images/test', 
                       help='输入图像路径或目录')
    parser.add_argument('--img-size', type=int, default=640, 
                       help='输入图像尺寸')
    parser.add_argument('--conf-thres', type=float, default=0.25, 
                       help='置信度阈值')
    parser.add_argument('--iou-thres', type=float, default=0.45, 
                       help='IoU阈值')
    parser.add_argument('--device', type=str, default='', 
                       help='运行设备')
    parser.add_argument('--save-dir', type=str, default='runs/detect', 
                       help='结果保存目录')
    parser.add_argument('--save-txt', action='store_true', 
                       help='保存检测结果为txt文件')
    parser.add_argument('--save-conf', action='store_true', 
                       help='保存置信度')
    parser.add_argument('--save-crop', action='store_true', 
                       help='保存裁剪的检测区域')
    parser.add_argument('--view-img', action='store_true', 
                       help='显示结果图像')
    parser.add_argument('--config', type=str, default='config.yaml', 
                       help='配置文件路径')
    
    return parser.parse_args()

def main():
    """主函数"""
    # 解析参数
    args = parse_args()
    
    # 创建检测器
    detector = TunnelIceDetector(
        weights_path=args.weights,
        config_path=args.config,
        device=args.device
    )
    
    # 检查输入源
    source = Path(args.source)
    if not source.exists():
        print(f"错误: 输入路径不存在: {source}")
        return
    
    # 执行检测
    if source.is_file():
        # 单张图像检测
        result = detector.detect_ice(
            source, 
            save_result=True, 
            save_dir=args.save_dir
        )
        print(f"检测完成，发现 {result['total_detections']} 个结冰区域")
        
    elif source.is_dir():
        # 批量检测
        results = detector.detect_batch(
            source, 
            save_result=True, 
            save_dir=args.save_dir
        )
        print(f"批量检测完成，处理了 {len(results)} 张图像")
        
    else:
        print(f"错误: 无效的输入路径: {source}")

if __name__ == "__main__":
    main()
