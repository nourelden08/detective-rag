@echo off
REM Builds the whole dataset. Activate the venv first:  D:\detective-rag\.venv\Scripts\activate
cd /d %~dp0
python scripts\download_musr.py || goto :error
python scripts\build_cases.py || goto :error
echo.
echo Expanding cases with Ollama (first 5 as a test - remove --limit 5 to do all 250)...
python scripts\expand_cases.py --limit 5 || goto :error
python scripts\build_chunks.py || goto :error
python scripts\build_eval.py || goto :error
python scripts\load_vectorstore.py || goto :error
echo.
echo All steps finished.
goto :eof
:error
echo A step failed - read the message above.
exit /b 1
