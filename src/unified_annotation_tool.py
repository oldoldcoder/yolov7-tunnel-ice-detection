#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一标注工具
功能：选择目录 -> 手动拉框标注 -> 自动保存到data目录
"""

import cv2
import numpy as np
import os
import shutil
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import json

class UnifiedAnnotationTool:
    def __init__(self):
        """初始化统一标注工具"""
        self.image = None
        self.image_path = None
        self.image_height = 0
        self.image_width = 0
        self.annotations = []
        self.current_annotation = None
        self.drawing = False
        self.start_point = None
        self.end_point = None
        self.current_image_index = 0
        self.image_files = []
        self.source_dir = ""
        self.data_dir = Path("data")
        
        # 创建data目录结构
        self.create_data_directories()
    
    def create_data_directories(self):
        """创建data目录结构"""
        dirs = [
            self.data_dir / "images" / "train",
            self.data_dir / "images" / "val",
            self.data_dir / "images" / "test",
            self.data_dir / "labels" / "train",
            self.data_dir / "labels" / "val",
            self.data_dir / "labels" / "test"
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def select_directory(self):
        """选择源图像目录"""
        root = tk.Tk()
        root.withdraw()  # 隐藏主窗口
        
        directory = filedialog.askdirectory(title="选择包含隧道图像的目录")
        
        if directory:
            self.source_dir = directory
            self.load_image_files()
            return True
        return False
    
    def load_image_files(self):
        """加载目录中的所有图像文件"""
        source_path = Path(self.source_dir)
        
        # 支持的图像格式
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        
        self.image_files = []
        for ext in image_extensions:
            self.image_files.extend(source_path.glob(f"*{ext}"))
            self.image_files.extend(source_path.glob(f"*{ext.upper()}"))
        
        self.image_files = sorted(self.image_files)
        
        print(f"找到 {len(self.image_files)} 张图像")
        for i, img_file in enumerate(self.image_files):
            print(f"{i+1}. {img_file.name}")
    
    def load_current_image(self):
        """加载当前图像"""
        if not self.image_files or self.current_image_index >= len(self.image_files):
            return False
        
        self.image_path = self.image_files[self.current_image_index]
        self.image = cv2.imread(str(self.image_path))
        
        if self.image is None:
            print(f"无法加载图像: {self.image_path}")
            return False
        
        self.image_height, self.image_width = self.image.shape[:2]
        self.annotations = []
        self.current_annotation = None
        
        print(f"\n当前图像: {self.image_path.name}")
        print(f"图像尺寸: {self.image_width} x {self.image_height}")
        print(f"进度: {self.current_image_index + 1}/{len(self.image_files)}")
        
        return True
    
    def pixel_to_yolo(self, x1, y1, x2, y2):
        """将像素坐标转换为YOLO格式"""
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1
        
        norm_center_x = center_x / self.image_width
        norm_center_y = center_y / self.image_height
        norm_width = width / self.image_width
        norm_height = height / self.image_height
        
        return norm_center_x, norm_center_y, norm_width, norm_height
    
    def mouse_callback(self, event, x, y, flags, param):
        """鼠标回调函数"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.current_annotation = None
        
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                display_image = self.image.copy()
                self.draw_annotations(display_image)
                cv2.rectangle(display_image, self.start_point, (x, y), (0, 255, 0), 2)
                cv2.imshow("标注工具", display_image)
        
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
            
            x1, y1 = self.start_point
            x2, y2 = self.end_point
            
            norm_center_x, norm_center_y, norm_width, norm_height = self.pixel_to_yolo(x1, y1, x2, y2)
            
            self.current_annotation = {
                'class_id': 0,
                'center_x': norm_center_x,
                'center_y': norm_center_y,
                'width': norm_width,
                'height': norm_height
            }
            
            print(f"标注完成: 中心({norm_center_x:.3f}, {norm_center_y:.3f}), 尺寸({norm_width:.3f}, {norm_height:.3f})")
            
            display_image = self.image.copy()
            self.draw_annotations(display_image)
            cv2.imshow("标注工具", display_image)
    
    def draw_annotations(self, image):
        """绘制所有标注"""
        for i, ann in enumerate(self.annotations):
            x1, y1, x2, y2 = self.yolo_to_pixel(
                ann['center_x'], ann['center_y'], ann['width'], ann['height']
            )
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(image, f"Ice {i+1}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        if self.current_annotation:
            x1, y1, x2, y2 = self.yolo_to_pixel(
                self.current_annotation['center_x'], 
                self.current_annotation['center_y'], 
                self.current_annotation['width'], 
                self.current_annotation['height']
            )
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, "Current", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    def yolo_to_pixel(self, norm_center_x, norm_center_y, norm_width, norm_height):
        """将YOLO格式转换为像素坐标"""
        center_x = norm_center_x * self.image_width
        center_y = norm_center_y * self.image_height
        width = norm_width * self.image_width
        height = norm_height * self.image_height
        
        x1 = int(center_x - width / 2)
        y1 = int(center_y - height / 2)
        x2 = int(center_x + width / 2)
        y2 = int(center_y + height / 2)
        
        return x1, y1, x2, y2
    
    def save_current_annotation(self):
        """保存当前标注"""
        if self.current_annotation:
            self.annotations.append(self.current_annotation.copy())
            print(f"已保存标注 {len(self.annotations)}")
            self.current_annotation = None
        else:
            print("没有当前标注可保存")
    
    def reset_current_annotation(self):
        """重置当前标注"""
        self.current_annotation = None
        print("已重置当前标注")
    
    def clear_all_annotations(self):
        """清除所有标注"""
        self.annotations = []
        self.current_annotation = None
        print("已清除所有标注")
    
    def save_to_data_directory(self, split='train'):
        """保存图像和标签到data目录"""
        if not self.image_path or not self.annotations:
            print("没有图像或标注可保存")
            return False
        
        # 复制图像到data目录
        image_name = self.image_path.name
        dst_image_path = self.data_dir / "images" / split / image_name
        shutil.copy2(self.image_path, dst_image_path)
        
        # 保存标签文件
        label_name = self.image_path.stem + '.txt'
        dst_label_path = self.data_dir / "labels" / split / label_name
        
        with open(dst_label_path, 'w') as f:
            for ann in self.annotations:
                f.write(f"{ann['class_id']} {ann['center_x']:.6f} {ann['center_y']:.6f} "
                       f"{ann['width']:.6f} {ann['height']:.6f}\n")
        
        print(f"已保存到data目录:")
        print(f"  图像: {dst_image_path}")
        print(f"  标签: {dst_label_path}")
        print(f"  标注数量: {len(self.annotations)}")
        
        return True
    
    def annotate_image(self):
        """标注当前图像"""
        if not self.load_current_image():
            return False
        
        print("\n标注操作:")
        print("- 鼠标左键拖拽: 绘制边界框")
        print("- 按 's': 保存当前标注")
        print("- 按 'r': 重置当前标注")
        print("- 按 'c': 清除所有标注")
        print("- 按 'n': 下一张图像")
        print("- 按 'p': 上一张图像")
        print("- 按 'q': 退出")
        print("- 按 '1': 保存到训练集")
        print("- 按 '2': 保存到验证集")
        print("- 按 '3': 保存到测试集")
        
        cv2.namedWindow("标注工具", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("标注工具", self.mouse_callback)
        
        display_image = self.image.copy()
        cv2.imshow("标注工具", display_image)
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_current_annotation()
            elif key == ord('r'):
                self.reset_current_annotation()
                display_image = self.image.copy()
                self.draw_annotations(display_image)
                cv2.imshow("标注工具", display_image)
            elif key == ord('c'):
                self.clear_all_annotations()
                display_image = self.image.copy()
                cv2.imshow("标注工具", display_image)
            elif key == ord('n'):
                if self.save_to_data_directory('train'):
                    self.next_image()
                break
            elif key == ord('p'):
                self.previous_image()
                break
            elif key == ord('1'):
                self.save_to_data_directory('train')
            elif key == ord('2'):
                self.save_to_data_directory('val')
            elif key == ord('3'):
                self.save_to_data_directory('test')
        
        cv2.destroyAllWindows()
        return True
    
    def next_image(self):
        """下一张图像"""
        if self.current_image_index < len(self.image_files) - 1:
            self.current_image_index += 1
            return True
        return False
    
    def previous_image(self):
        """上一张图像"""
        if self.current_image_index > 0:
            self.current_image_index -= 1
            return True
        return False
    
    def run(self):
        """运行标注工具"""
        print("=== 统一标注工具 ===")
        print("功能: 选择目录 -> 手动拉框标注 -> 自动保存到data目录")
        print()
        
        # 选择目录
        if not self.select_directory():
            print("未选择目录，退出")
            return
        
        print(f"已选择目录: {self.source_dir}")
        print(f"找到 {len(self.image_files)} 张图像")
        
        if not self.image_files:
            print("目录中没有找到图像文件")
            return
        
        # 开始标注
        while self.current_image_index < len(self.image_files):
            if not self.annotate_image():
                break
            
            # 询问是否继续
            if self.current_image_index < len(self.image_files) - 1:
                continue_input = input(f"\n继续标注下一张图像? (y/n): ")
                if continue_input.lower() != 'y':
                    break
        
        print("\n标注完成!")
        print(f"共处理 {self.current_image_index + 1} 张图像")
        
        # 显示统计信息
        self.show_statistics()
    
    def show_statistics(self):
        """显示统计信息"""
        train_images = len(list((self.data_dir / "images" / "train").glob("*")))
        val_images = len(list((self.data_dir / "images" / "val").glob("*")))
        test_images = len(list((self.data_dir / "images" / "test").glob("*")))
        
        train_labels = len(list((self.data_dir / "labels" / "train").glob("*.txt")))
        val_labels = len(list((self.data_dir / "labels" / "val").glob("*.txt")))
        test_labels = len(list((self.data_dir / "labels" / "test").glob("*.txt")))
        
        print("\n=== 数据统计 ===")
        print(f"训练集: {train_images} 张图像, {train_labels} 个标签文件")
        print(f"验证集: {val_images} 张图像, {val_labels} 个标签文件")
        print(f"测试集: {test_images} 张图像, {test_labels} 个标签文件")
        print(f"总计: {train_images + val_images + test_images} 张图像")

def main():
    """主函数"""
    try:
        tool = UnifiedAnnotationTool()
        tool.run()
    except KeyboardInterrupt:
        print("\n用户中断，退出")
    except Exception as e:
        print(f"错误: {e}")

if __name__ == "__main__":
    main()
