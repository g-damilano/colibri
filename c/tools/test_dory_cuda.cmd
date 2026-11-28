@echo off
setlocal
if "%~2"=="" (
  echo Usage: test_dory_cuda.cmd CUDA_TOOLKIT_DIR BACKEND_DIR
  exit /b 2
)
if not defined DORY_MSVC_SETUP (
  echo Set DORY_MSVC_SETUP to the verified compiler environment batch file.
  exit /b 2
)
call "%DORY_MSVC_SETUP%"
if errorlevel 1 exit /b 1
set "DORY_CUDA=%~f1"
set "DORY_BACKEND=%~f2"
if not defined DORY_ARCH set "DORY_ARCH=sm_120"
if not exist "%DORY_BACKEND%\coli_cuda.lib" exit /b 2
pushd "%~dp0.."
"%DORY_CUDA%\bin\nvcc.exe" --use-local-env -O3 -std=c++17 -ftz=false -arch=%DORY_ARCH% -Werror all-warnings -Xcompiler=-W3,/WX,/MD tests/test_cuda_chain.cu "%DORY_BACKEND%\coli_cuda.lib" -o "%DORY_BACKEND%\cuda_chain_test.exe"
set "DORY_RESULT=%ERRORLEVEL%"
popd
if not "%DORY_RESULT%"=="0" exit /b %DORY_RESULT%
"%DORY_BACKEND%\cuda_chain_test.exe"
if errorlevel 1 exit /b 1
pushd "%~dp0.."
"%DORY_CUDA%\bin\nvcc.exe" --use-local-env -O3 -std=c++17 -ftz=false -arch=%DORY_ARCH% -Werror all-warnings -Xcompiler=-W3,/WX,/MD,/fp:strict tests/test_dory_cuda_chain.cu "%DORY_BACKEND%\coli_cuda.lib" -o "%DORY_BACKEND%\dory_cuda_chain_test.exe"
set "DORY_RESULT=%ERRORLEVEL%"
popd
if not "%DORY_RESULT%"=="0" exit /b %DORY_RESULT%
"%DORY_BACKEND%\dory_cuda_chain_test.exe"
exit /b %ERRORLEVEL%
