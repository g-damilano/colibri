@echo off
setlocal
if "%~3"=="" (
  echo Usage: build_dory_activity.cmd CUDA_DIR CUPTI_SDK_DIR OUTPUT_DIR
  exit /b 2
)
if not defined DORY_MSVC_SETUP exit /b 2
call "%DORY_MSVC_SETUP%"
if errorlevel 1 exit /b 1
if not exist "%~3" mkdir "%~3"
cl /nologo /O2 /std:c++17 /W3 /WX /MD /EHsc /LD /I"%~1\include" /I"%~2\include" "%~dp0dory_activity.cpp" "%~2\lib\cupti.lib" /Fo"%~3\dory_activity.obj" /link /OUT:"%~3\dory_activity.dll" /IMPLIB:"%~3\dory_activity.lib"
if errorlevel 1 exit /b 1
copy /y "%~2\lib\cupti64_2026.1.0.dll" "%~3\" >nul
exit /b %ERRORLEVEL%
