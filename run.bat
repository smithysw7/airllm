@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================
echo   AirLLM 本地大模型 - 网页界面一键启动
echo ============================================
echo.

REM ---- 0. 自动探测 Python 解释器（不写死任何个人路径）----
set "PYEXE="
REM 优先用 Windows 官方 Python 启动器 py -3
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 --version >nul 2>nul
    if not errorlevel 1 set "PYEXE=py -3"
)
REM 退而求其次：PATH 里的 python
if not defined PYEXE (
    where python >nul 2>nul
    if not errorlevel 1 set "PYEXE=python"
)
if not defined PYEXE (
    echo [错误] 没找到 Python。请先安装 Python 3.10+（勾选 "Add to PATH"），
    echo        或安装 Windows Store 版（自带 py 启动器），再重新运行本脚本。
    pause
    exit /b 1
)
echo 使用 Python： %PYEXE%

REM ---- 1. 创建项目专属环境（隔离依赖，不污染系统其他 Python）----
if not exist ".venv\Scripts\python.exe" (
    echo [1/4] 首次运行：正在创建独立 Python 环境 (.venv) ...
    %PYEXE% -m venv .venv
)

REM ---- 2. 安装 CUDA 版 torch（让模型跑在显卡上）----
echo [2/4] 正在安装 / 更新依赖（首次会下载几个 GB，请耐心等待）...
.venv\Scripts\python.exe -m pip install -U pip wheel
.venv\Scripts\pip.exe install --extra-index-url https://download.pytorch.org/whl/cu128 torch torchvision
.venv\Scripts\pip.exe install -r requirements_ui.txt

REM ---- 3. 启动界面 ----
echo [3/4] 启动网页界面 ...
echo.
echo   启动后请用浏览器打开： http://localhost:7860
echo   界面里：① 选模型 → ② 下载模型 → ③ 加载并启动 → 开始聊天
echo   （模型默认存到项目目录下的 airllm_models 文件夹，Qwen3.8-27B 约 53GB）
echo.
.venv\Scripts\python.exe app.py

echo.
echo 界面已关闭。按任意键退出。
pause >nul
