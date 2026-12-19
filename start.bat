@echo off
chcp 65001 >nul
setlocal
title GitHub 精准检索
cd /d "%~dp0"

set "PY="
for %%C in ("python" "py -3" "python3") do (
  if not defined PY (
    %%~C -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY=%%~C"
  )
)
if not defined PY goto nopython

set "PYTHONUTF8=1"
echo 正在启动 GitHub 精准检索...
echo 浏览器若没有自动打开，请使用下面打印的地址。
echo 停止服务：按 Ctrl+C，或直接关闭这个窗口。
echo.
%PY% app.py --open %*
set "EXITCODE=%ERRORLEVEL%"
echo.
echo 服务已停止（退出码 %EXITCODE%）。
if not defined NO_PAUSE pause
exit /b %EXITCODE%

:nopython
echo.
echo 未找到 Python 3.10 或更新版本。
echo 请先安装 Python：https://www.python.org/downloads/
echo 安装第一页务必勾选 "Add python.exe to PATH"，装完重新打开这个文件。
echo.
pause
exit /b 1
