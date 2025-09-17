@echo off
echo ========================================
echo YOLOv7 隧道结冰检测 - 数据准备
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
echo 检查数据目录...
if not exist "data\images" (
    echo 错误: 未找到 data\images 目录
    echo 请确保数据目录结构正确
    pause
    exit /b 1
)

echo.
echo 开始数据准备...
python src\data_preparation.py

echo.
echo 数据准备完成！
echo 数据集配置文件已创建: dataset.yaml
echo.
pause
