@echo off
echo 激活虚拟环境...
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo 错误: 激活虚拟环境失败，请先运行 setup_venv.bat
    pause
    exit /b 1
)
echo 虚拟环境已激活
echo 当前Python路径: 
where python
echo.
echo 可用的命令:
echo   prepare_data.bat  - 准备数据
echo   train.bat         - 开始训练
echo   detect.bat        - 模型推理
echo   evaluate.bat      - 模型评估
echo   demo.bat          - 运行演示
echo.
cmd /k
