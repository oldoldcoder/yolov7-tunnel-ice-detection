#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv7 隧道结冰检测训练脚本
"""

import os
import sys
import yaml
import torch
import argparse
from pathlib import Path
import logging
from datetime import datetime

# 添加YOLOv7路径到系统路径
sys.path.append('yolov7')
from yolov7.train import train
from yolov7.utils.general import set_logging, check_dataset, check_file
from yolov7.utils.torch_utils import select_device

def setup_logging():
    """设置日志"""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"training_{timestamp}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLOv7 隧道结冰检测训练')
    
    # 数据相关参数
    parser.add_argument('--data', type=str, default='dataset.yaml', 
                       help='数据集配置文件路径')
    parser.add_argument('--img', type=int, default=640, 
                       help='输入图片尺寸')
    parser.add_argument('--batch-size', type=int, default=16, 
                       help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, 
                       help='训练轮数')
    
    # 模型相关参数
    parser.add_argument('--cfg', type=str, default='yolov7/cfg/training/yolov7.yaml', 
                       help='模型配置文件路径')
    parser.add_argument('--weights', type=str, default='yolov7.pt', 
                       help='预训练权重路径')
    parser.add_argument('--name', type=str, default='tunnel_ice_detection', 
                       help='实验名称')
    
    # 训练相关参数
    parser.add_argument('--device', type=str, default='', 
                       help='训练设备 (cpu, 0, 1, 2, 3, ...)')
    parser.add_argument('--workers', type=int, default=8, 
                       help='数据加载器工作进程数')
    parser.add_argument('--project', type=str, default='runs/train', 
                       help='保存训练结果的目录')
    
    # 优化器参数
    parser.add_argument('--lr0', type=float, default=0.01, 
                       help='初始学习率')
    parser.add_argument('--lrf', type=float, default=0.1, 
                       help='最终学习率比例')
    parser.add_argument('--momentum', type=float, default=0.937, 
                       help='SGD动量')
    parser.add_argument('--weight-decay', type=float, default=0.0005, 
                       help='权重衰减')
    parser.add_argument('--warmup-epochs', type=int, default=3, 
                       help='预热轮数')
    parser.add_argument('--warmup-momentum', type=float, default=0.8, 
                       help='预热动量')
    parser.add_argument('--warmup-bias-lr', type=float, default=0.1, 
                       help='预热偏置学习率')
    
    # 数据增强参数
    parser.add_argument('--hsv-h', type=float, default=0.015, 
                       help='HSV色调增强')
    parser.add_argument('--hsv-s', type=float, default=0.7, 
                       help='HSV饱和度增强')
    parser.add_argument('--hsv-v', type=float, default=0.4, 
                       help='HSV明度增强')
    parser.add_argument('--degrees', type=float, default=0.0, 
                       help='旋转角度范围')
    parser.add_argument('--translate', type=float, default=0.1, 
                       help='平移范围')
    parser.add_argument('--scale', type=float, default=0.5, 
                       help='缩放范围')
    parser.add_argument('--shear', type=float, default=0.0, 
                       help='剪切角度范围')
    parser.add_argument('--perspective', type=float, default=0.0, 
                       help='透视变换概率')
    parser.add_argument('--flipud', type=float, default=0.0, 
                       help='上下翻转概率')
    parser.add_argument('--fliplr', type=float, default=0.5, 
                       help='左右翻转概率')
    parser.add_argument('--mosaic', type=float, default=1.0, 
                       help='马赛克增强概率')
    parser.add_argument('--mixup', type=float, default=0.0, 
                       help='混合增强概率')
    
    # 其他参数
    parser.add_argument('--resume', action='store_true', 
                       help='从上次检查点恢复训练')
    parser.add_argument('--nosave', action='store_true', 
                       help='不保存检查点')
    parser.add_argument('--noplots', action='store_true', 
                       help='不保存训练图表')
    parser.add_argument('--evolve', type=int, nargs='?', const=300, 
                       help='超参数进化')
    parser.add_argument('--bucket', type=str, default='', 
                       help='gsutil bucket')
    parser.add_argument('--cache', type=str, nargs='?', const='ram', 
                       help='图像缓存 (ram, disk)')
    parser.add_argument('--image-weights', action='store_true', 
                       help='使用加权图像选择进行训练')
    parser.add_argument('--multi-scale', action='store_true', 
                       help='多尺度训练')
    parser.add_argument('--single-cls', action='store_true', 
                       help='单类训练')
    parser.add_argument('--optimizer', type=str, choices=['SGD', 'Adam', 'AdamW'], 
                       default='SGD', help='优化器')
    parser.add_argument('--sync-bn', action='store_true', 
                       help='使用SyncBatchNorm')
    parser.add_argument('--workers', type=int, default=8, 
                       help='最大数据加载器工作进程数')
    parser.add_argument('--project', type=str, default='runs/train', 
                       help='保存训练结果的目录')
    parser.add_argument('--entity', type=str, default=None, 
                       help='W&B实体')
    parser.add_argument('--upload_dataset', action='store_true', 
                       help='上传数据集到W&B')
    parser.add_argument('--bbox_interval', type=int, default=-1, 
                       help='设置边界框日志间隔')
    parser.add_argument('--artifact_alias', type=str, default='latest', 
                       help='W&B artifact别名')
    
    return parser.parse_args()

def check_requirements():
    """检查训练环境要求"""
    logger = logging.getLogger(__name__)
    
    # 检查CUDA可用性
    if torch.cuda.is_available():
        logger.info(f"CUDA可用，GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        logger.warning("CUDA不可用，将使用CPU训练")
    
    # 检查数据集
    if not os.path.exists('../dataset.yaml'):
        logger.error("未找到dataset.yaml文件，请先运行data_preparation.py")
        return False
    
    return True

def main():
    """主训练函数"""
    # 设置日志
    logger = setup_logging()
    logger.info("开始YOLOv7隧道结冰检测训练...")
    
    # 解析参数
    opt = parse_args()
    
    # 检查环境
    if not check_requirements():
        logger.error("环境检查失败，退出训练")
        return
    
    # 设置设备
    device = select_device(opt.device)
    logger.info(f"使用设备: {device}")
    
    # 检查数据集
    data_dict = check_dataset(opt.data)
    logger.info(f"数据集信息: {data_dict}")
    
    # 设置日志
    set_logging()
    
    # 开始训练
    try:
        logger.info("开始训练...")
        train(
            opt.data,
            opt.img,
            opt.batch_size,
            opt.epochs,
            opt.weights,
            opt.cfg,
            opt.device,
            opt.workers,
            opt.project,
            opt.name,
            opt.exist_ok,
            opt.optimizer,
            opt.sync_bn,
            opt.resume,
            opt.nosave,
            opt.noplots,
            opt.hyp,
            opt.evolve,
            opt.bucket,
            opt.cache,
            opt.image_weights,
            opt.quad,
            opt.cos_lr,
            opt.label_smoothing,
            opt.patience,
            opt.freeze,
            opt.multi_scale,
            opt.overlap_mask,
            opt.mask_ratio,
            opt.dropout,
            opt.val,
            opt.save_dir,
            opt.upload_dataset,
            opt.bbox_interval,
            opt.artifact_alias,
            opt.quad,
            opt.cos_lr,
            opt.label_smoothing,
            opt.patience,
            opt.freeze,
            opt.multi_scale,
            opt.overlap_mask,
            opt.mask_ratio,
            opt.dropout,
            opt.val,
            opt.save_dir,
            opt.upload_dataset,
            opt.bbox_interval,
            opt.artifact_alias
        )
        logger.info("训练完成！")
        
    except Exception as e:
        logger.error(f"训练过程中出现错误: {str(e)}")
        raise

if __name__ == "__main__":
    main()
