@echo off
echo ========================================
echo YOLOv7 隧道结冰检测系统 - 完整环境设置
echo ========================================
echo.

echo 1. 检查Python环境...
python --version
if %errorlevel% neq 0 (
    echo 错误: 未找到Python，请先安装Python 3.7+
    pause
    exit /b 1
)

echo.
echo 2. 切换到项目根目录...
cd /d "%~dp0.."

echo.
echo 3. 创建虚拟环境...
if exist "venv" (
    echo 虚拟环境已存在，跳过创建
) else (
    python -m venv venv
    if %errorlevel% neq 0 (
        echo 错误: 创建虚拟环境失败
        pause
        exit /b 1
    )
    echo 虚拟环境创建成功
)

echo.
echo 4. 激活虚拟环境...
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo 错误: 激活虚拟环境失败
    pause
    exit /b 1
)

echo.
echo 5. 升级pip...
python -m pip install --upgrade pip

echo.
echo 6. 安装依赖包...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo 警告: 依赖包安装可能有问题，请检查网络连接
)

echo.
echo 7. 设置YOLOv7环境...
python src\setup_yolov7.py
if %errorlevel% neq 0 (
    echo 错误: YOLOv7环境设置失败
    pause
    exit /b 1
)

echo.
echo 8. 创建目录结构...
python -c "import sys; sys.path.append('src'); from utils import create_directory_structure; create_directory_structure()"

echo.
echo 9. 创建数据集配置文件...
python -c "import sys; sys.path.append('src'); from data_preparation import DataPreparator; preparator = DataPreparator(); preparator.create_dataset_yaml()"

echo.
echo ========================================
echo 环境设置完成！
echo ========================================
echo.
echo 下一步:
echo 1. 激活虚拟环境: scripts\activate_venv.bat
echo 2. 将隧道图像放入 data/images/train/ 目录
echo 3. 创建对应的标签文件放入 data/labels/train/ 目录
echo 4. 运行 scripts\prepare_data.bat 准备数据
echo 5. 运行 scripts\train.bat 开始训练
echo.
echo 注意: 每次使用前都需要先激活虚拟环境
echo.
pause
