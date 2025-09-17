@echo off
echo ========================================
echo YOLOv7 隧道结冰检测 - 演示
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
echo 可用的演示选项:
echo 1. 查看项目信息
echo 2. 检测演示
echo 3. 训练演示
echo.

set /p choice="请选择演示类型 (1-3): "

if "%choice%"=="1" (
    echo.
    echo 运行项目信息演示...
    python src\run_demo.py --demo info
) else if "%choice%"=="2" (
    echo.
    echo 运行检测演示...
    set WEIGHTS_PATH=runs/train/tunnel_ice_detection/weights/best.pt
    if exist "%WEIGHTS_PATH%" (
        python src\run_demo.py --demo detection --weights %WEIGHTS_PATH%
    ) else (
        echo 错误: 未找到训练好的模型文件
        echo 请先完成模型训练
    )
) else if "%choice%"=="3" (
    echo.
    echo 运行训练演示...
    python src\run_demo.py --demo training
) else (
    echo 无效选择，请重新运行
)

echo.
pause
