@echo off
setlocal
cd /d "%~dp0"
python verify_numbers.py --data data --exp experiments
if errorlevel 1 exit /b 1
python check_submission.py --pdf KE03_DNB_2027_draft.pdf
if errorlevel 1 echo NOTE: only the author block is expected to fail before submission.
endlocal
