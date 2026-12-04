@echo off
REM Build a standalone Windows app into dist\OmniDesk\OmniDesk.exe
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Run setup.bat first & exit /b 1)
pip install pyinstaller
pyinstaller --noconfirm --clean --windowed --name OmniDesk ^
  --icon assets\icon.ico ^
  --paths src ^
  --collect-submodules omnidesk ^
  --collect-data rapidocr_onnxruntime ^
  --add-data "sample_library;sample_library" ^
  --add-data "eval;eval" ^
  launcher.py || exit /b 1
echo.
echo Built: dist\OmniDesk\OmniDesk.exe
pause
