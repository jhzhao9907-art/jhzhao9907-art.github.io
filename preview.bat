@echo off
echo Building and starting local preview at http://127.0.0.1:8090 ...
if exist "..\latent-guard\.venv\Scripts\python.exe" (
    "..\latent-guard\.venv\Scripts\python.exe" "%~dp0build.py" --serve --port 8090
) else (
    python "%~dp0build.py" --serve --port 8090
)
