@echo off
setlocal
set "EXP_NAME=%~1"
if not defined EXP_NAME set "EXP_NAME=gpu_benchmark"
python "%~dp0run_benchmark.py" --suite --device cuda --exp_name "%EXP_NAME%" --jsonl "%EXP_NAME%.jsonl"
exit /b %errorlevel%
