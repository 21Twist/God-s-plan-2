@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在检测本文件夹内的图纸图片，请稍候...
E:\pythonTools\python.exe detect_folder.py
