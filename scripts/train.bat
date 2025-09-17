@echo off
echo ========================================
echo YOLOv7 隧道结冰检测 - 开始训练
echo ========================================
echo.

echo 检查虚拟环境...
if not exist "venv" (
    echo 错误: 未找到虚拟环境
    echo 请先运行 scripts\setup.bat 设置环境
    pause
    exit /b 1
)

echo 激活虚拟环境...
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo 错误: 激活虚拟环境失败
    pause
    exit /b 1
)

echo.
echo 检查训练环境...
if not exist "dataset.yaml" (
    echo 错误: 未找到dataset.yaml文件
    echo 请先运行 scripts\prepare_data.bat 准备数据
    pause
    exit /b 1
)

if not exist "yolov7" (
    echo 错误: 未找到yolov7目录
    echo 请先运行 scripts\setup.bat 设置环境
    pause
    exit /b 1
)

echo.
echo 开始训练...
echo 训练参数可以在 config\config.yaml 中调整
echo.

python src\train.py --data dataset.yaml --img 640 --batch-size 16 --epochs 100 --name tunnel_ice_detection

echo.
echo 训练完成！结果保存在 runs/train/ 目录
echo.
pause
