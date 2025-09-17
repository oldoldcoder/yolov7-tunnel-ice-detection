#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv7 环境设置脚本
自动下载和配置YOLOv7代码
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path
import logging

def setup_logging():
    """设置日志"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def run_command(command, cwd=None):
    """运行命令"""
    logger = logging.getLogger(__name__)
    logger.info(f"执行命令: {command}")
    
    try:
        result = subprocess.run(
            command, 
            shell=True, 
            cwd=cwd, 
            check=True, 
            capture_output=True, 
            text=True
        )
        logger.info("命令执行成功")
        return result
    except subprocess.CalledProcessError as e:
        logger.error(f"命令执行失败: {e}")
        logger.error(f"错误输出: {e.stderr}")
        raise

def download_yolov7():
    """下载YOLOv7代码"""
    logger = logging.getLogger(__name__)
    
    # 检查是否已经存在yolov7目录
    if os.path.exists('yolov7'):
        logger.info("YOLOv7目录已存在，跳过下载")
        return
    
    logger.info("开始下载YOLOv7代码...")
    
    # 使用git克隆YOLOv7仓库
    try:
        run_command("git clone https://github.com/WongKinYiu/yolov7.git")
        logger.info("YOLOv7代码下载完成")
    except Exception as e:
        logger.error(f"下载YOLOv7失败: {e}")
        # 如果git克隆失败，尝试手动下载
        logger.info("尝试手动下载YOLOv7...")
        download_yolov7_manual()

def download_yolov7_manual():
    """手动下载YOLOv7（当git不可用时）"""
    logger = logging.getLogger(__name__)
    
    try:
        import urllib.request
        import zipfile
        
        # 下载ZIP文件
        url = "https://github.com/WongKinYiu/yolov7/archive/refs/heads/main.zip"
        zip_path = "yolov7.zip"
        
        logger.info("下载YOLOv7 ZIP文件...")
        urllib.request.urlretrieve(url, zip_path)
        
        # 解压ZIP文件
        logger.info("解压YOLOv7...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall()
        
        # 重命名目录
        if os.path.exists('yolov7-main'):
            shutil.move('yolov7-main', 'yolov7')
        
        # 删除ZIP文件
        os.remove(zip_path)
        
        logger.info("YOLOv7手动下载完成")
        
    except Exception as e:
        logger.error(f"手动下载YOLOv7失败: {e}")
        raise

def install_requirements():
    """安装依赖包"""
    logger = logging.getLogger(__name__)
    
    logger.info("安装Python依赖包...")
    
    # 安装基础依赖
    run_command("pip install -r requirements.txt")
    
    # 安装YOLOv7特定依赖
    if os.path.exists('yolov7/requirements.txt'):
        run_command("pip install -r yolov7/requirements.txt")
    
    logger.info("依赖包安装完成")

def download_pretrained_weights():
    """下载预训练权重"""
    logger = logging.getLogger(__name__)
    
    weights_dir = Path("weights")
    weights_dir.mkdir(exist_ok=True)
    
    # YOLOv7预训练权重URL
    weights_urls = {
        "yolov7.pt": "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt",
        "yolov7x.pt": "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7x.pt",
        "yolov7-w6.pt": "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-w6.pt"
    }
    
    for weight_name, url in weights_urls.items():
        weight_path = weights_dir / weight_name
        
        if weight_path.exists():
            logger.info(f"{weight_name} 已存在，跳过下载")
            continue
        
        try:
            logger.info(f"下载 {weight_name}...")
            import urllib.request
            urllib.request.urlretrieve(url, weight_path)
            logger.info(f"{weight_name} 下载完成")
        except Exception as e:
            logger.warning(f"下载 {weight_name} 失败: {e}")

def create_directories():
    """创建必要的目录结构"""
    logger = logging.getLogger(__name__)
    
    directories = [
        "data/images/train",
        "data/images/val", 
        "data/images/test",
        "data/labels/train",
        "data/labels/val",
        "data/labels/test",
        "runs/train",
        "runs/detect",
        "runs/evaluate",
        "logs",
        "weights"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"创建目录: {directory}")

def create_dataset_yaml():
    """创建数据集配置文件"""
    logger = logging.getLogger(__name__)
    
    dataset_config = {
        'path': 'data',
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': 1,
        'names': ['ice']
    }
    
    with open('dataset.yaml', 'w', encoding='utf-8') as f:
        import yaml
        yaml.dump(dataset_config, f, default_flow_style=False, allow_unicode=True)
    
    logger.info("数据集配置文件已创建: dataset.yaml")

def verify_installation():
    """验证安装"""
    logger = logging.getLogger(__name__)
    
    logger.info("验证安装...")
    
    # 检查YOLOv7目录
    if not os.path.exists('yolov7'):
        logger.error("YOLOv7目录不存在")
        return False
    
    # 检查关键文件
    key_files = [
        'yolov7/train.py',
        'yolov7/detect.py',
        'yolov7/models/yolo.py',
        'yolov7/utils/general.py'
    ]
    
    for file_path in key_files:
        if not os.path.exists(file_path):
            logger.error(f"关键文件不存在: {file_path}")
            return False
    
    # 检查Python包
    try:
        import torch
        import cv2
        import numpy as np
        import matplotlib
        logger.info("Python包导入成功")
    except ImportError as e:
        logger.error(f"Python包导入失败: {e}")
        return False
    
    logger.info("安装验证通过")
    return True

def main():
    """主函数"""
    logger = setup_logging()
    
    logger.info("开始设置YOLOv7隧道结冰检测环境...")
    
    try:
        # 1. 创建目录结构
        logger.info("1. 创建目录结构...")
        create_directories()
        
        # 2. 下载YOLOv7代码
        logger.info("2. 下载YOLOv7代码...")
        download_yolov7()
        
        # 3. 安装依赖包
        logger.info("3. 安装依赖包...")
        install_requirements()
        
        # 4. 下载预训练权重
        logger.info("4. 下载预训练权重...")
        download_pretrained_weights()
        
        # 5. 创建数据集配置
        logger.info("5. 创建数据集配置...")
        create_dataset_yaml()
        
        # 6. 验证安装
        logger.info("6. 验证安装...")
        if verify_installation():
            logger.info("环境设置完成！")
            logger.info("\n下一步:")
            logger.info("1. 将您的隧道结冰图像放入 data/images/ 目录")
            logger.info("2. 创建对应的标签文件放入 data/labels/ 目录")
            logger.info("3. 运行 python data_preparation.py 准备数据")
            logger.info("4. 运行 python train.py 开始训练")
        else:
            logger.error("环境设置失败，请检查错误信息")
            
    except Exception as e:
        logger.error(f"设置过程中出现错误: {e}")
        raise

if __name__ == "__main__":
    main()
