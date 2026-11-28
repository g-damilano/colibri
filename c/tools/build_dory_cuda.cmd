@echo off
setlocal
if "%~2"=="" (
  echo Usage: build_dory_cuda.cmd CUDA_TOOLKIT_DIR OUTPUT_DIR [sm_120]
  exit /b 2
)
set "CUDA_PATH=%~f1"
set "DORY_OUT=%~f2"
set "DORY_ARCH=%~3"
if not defined DORY_ARCH set "DORY_ARCH=sm_120"
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
  echo CUDA compiler not found under "%CUDA_PATH%".
  exit /b 2
)
if defined DORY_MSVC_SETUP (
  if not exist "%DORY_MSVC_SETUP%" exit /b 2
  call "%DORY_MSVC_SETUP%"
  if errorlevel 1 exit /b 1
  goto compiler_ready
)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" exit /b 2
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "DORY_VS=%%i"
if not defined DORY_VS (
  echo MSVC x64 C++ build tools are missing. A Visual Studio installation entry alone is not sufficient.
  exit /b 2
)
call "%DORY_VS%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
:compiler_ready
where cl.exe >nul 2>nul
if errorlevel 1 exit /b 2
if not exist "%DORY_OUT%" mkdir "%DORY_OUT%"
pushd "%~dp0.."
"%CUDA_PATH%\bin\nvcc.exe" --use-local-env -O3 -std=c++17 -ftz=false -arch=%DORY_ARCH% -Werror all-warnings -Xcompiler=-W3,/WX,/MD -shared -DCOLI_CUDA_BUILDING_DLL -L"%CUDA_PATH%\lib\x64" -lcudart backend_cuda.cu cuda_chain.cu cu_xb.cu backend_cuda_ink.cu -o "%DORY_OUT%\coli_cuda.dll"
set "DORY_RESULT=%ERRORLEVEL%"
popd
if not "%DORY_RESULT%"=="0" exit /b %DORY_RESULT%
copy /y "%CUDA_PATH%\bin\x64\cudart64_13.dll" "%DORY_OUT%\cudart64_13.dll" >nul
if errorlevel 1 exit /b 1
exit /b 0
