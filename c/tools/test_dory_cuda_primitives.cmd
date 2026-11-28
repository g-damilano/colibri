@echo off
setlocal
if "%~2"=="" (
  echo Usage: test_dory_cuda_primitives.cmd CUDA_TOOLKIT_DIR OUTPUT_DIR
  exit /b 2
)
if not defined DORY_MSVC_SETUP exit /b 2
call "%DORY_MSVC_SETUP%"
if errorlevel 1 exit /b 1
set "DORY_CUDA=%~f1"
set "DORY_OUT=%~f2"
if not defined DORY_ARCH set "DORY_ARCH=sm_120"
if not exist "%DORY_OUT%" mkdir "%DORY_OUT%"
pushd "%~dp0.."
"%DORY_CUDA%\bin\nvcc.exe" --use-local-env -O3 -std=c++17 -ftz=false -arch=%DORY_ARCH% -Werror all-warnings -Xcompiler=-W3,/WX,/MD,/fp:strict tests/test_dory_cuda_kernels.cu -o "%DORY_OUT%\dory_cuda_primitives.exe"
set "DORY_RESULT=%ERRORLEVEL%"
popd
if not "%DORY_RESULT%"=="0" exit /b %DORY_RESULT%
"%DORY_OUT%\dory_cuda_primitives.exe"
exit /b %ERRORLEVEL%
