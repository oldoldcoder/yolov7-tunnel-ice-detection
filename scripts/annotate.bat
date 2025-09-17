@echo off
echo ========================================
echo 隧道结冰标注工具
echo ========================================
echo.

echo 激活虚拟环境...
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo 错误: 虚拟环境激活失败
    pause
    exit /b 1
)

echo.
echo 启动标注工具...
python src\unified_annotation_tool.py

echo.
echo 标注工具已退出
pause
