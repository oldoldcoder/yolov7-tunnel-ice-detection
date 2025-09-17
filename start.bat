@echo off
echo ========================================
echo YOLOv7 隧道结冰检测系统
echo ========================================
echo.

echo 请选择操作:
echo 1. 环境设置 (首次使用)
echo 2. 激活虚拟环境
echo 3. 数据准备
echo 4. 开始训练
echo 5. 模型推理
echo 6. 模型评估
echo 7. 运行演示
echo 8. 退出
echo.

set /p choice="请输入选择 (1-8): "

if "%choice%"=="1" (
    echo.
    echo 运行环境设置...
    scripts\setup.bat
) else if "%choice%"=="2" (
    echo.
    echo 激活虚拟环境...
    scripts\activate_venv.bat
) else if "%choice%"=="3" (
    echo.
    echo 运行数据准备...
    scripts\prepare_data.bat
) else if "%choice%"=="4" (
    echo.
    echo 开始训练...
    scripts\train.bat
) else if "%choice%"=="5" (
    echo.
    echo 模型推理...
    scripts\detect.bat
) else if "%choice%"=="6" (
    echo.
    echo 模型评估...
    scripts\evaluate.bat
) else if "%choice%"=="7" (
    echo.
    echo 运行演示...
    scripts\demo.bat
) else if "%choice%"=="8" (
    echo.
    echo 退出程序
    exit /b 0
) else (
    echo.
    echo 无效选择，请重新运行
    pause
    goto :eof
)

echo.
pause
