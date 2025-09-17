@echo off
echo ========================================
echo YOLOv7 隧道结冰检测 - 模型评估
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

set WEIGHTS_PATH=runs/train/tunnel_ice_detection/weights/best.pt

echo.
echo 检查模型文件...
if not exist "%WEIGHTS_PATH%" (
    echo 错误: 未找到训练好的模型文件
    echo 路径: %WEIGHTS_PATH%
    echo 请先完成模型训练
    pause
    exit /b 1
)

echo.
echo 检查测试数据...
if not exist "data\images\test" (
    echo 错误: 未找到测试图像目录
    echo 请确保 data\images\test 目录存在并包含测试图像
    pause
    exit /b 1
)

if not exist "data\labels\test" (
    echo 错误: 未找到测试标签目录
    echo 请确保 data\labels\test 目录存在并包含测试标签
    pause
    exit /b 1
)

echo.
echo 开始模型评估...
python src\evaluate.py --weights %WEIGHTS_PATH% --test-images data\images\test --test-labels data\labels\test

echo.
echo 评估完成！结果保存在 runs/evaluate/ 目录
echo.
pause
