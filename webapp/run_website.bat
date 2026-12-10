@echo off
rem Final thesis model: ConvNeXt-Small + mBERT, 256 px
set BACKBONE=convnext_small
set IMAGE_SIZE=256
cd /d "%~dp0.."
python webapp\app.py
pause
