@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动拍照检测（CZUR 扫描仪）...
E:\pythonTools\python.exe detect_scan_one.py
