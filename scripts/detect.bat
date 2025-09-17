@echo off
echo ========================================
echo YOLOv7 隧道结冰检测 - 模型推理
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
echo 模型文件: %WEIGHTS_PATH%
echo.

if "%1"=="" (
    echo 使用方法:
    echo   detect.bat ^<图像路径或目录^>
    echo.
    echo 示例:
    echo   detect.bat data/images/test/sample.jpg
    echo   detect.bat data/images/test/
    echo.
    set /p SOURCE="请输入图像路径或目录: "
) else (
    set SOURCE=%1
)

echo.
echo 开始检测...
python src\detect.py --weights %WEIGHTS_PATH% --source "%SOURCE%"

echo.
echo 检测完成！结果保存在 runs/detect/ 目录
echo.
pause
