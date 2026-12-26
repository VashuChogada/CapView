@echo off
setlocal
cd /d "%~dp0"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
  echo Could not find Visual Studio / Build Tools with the C++ workload.
  exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

if not exist build mkdir build
if not defined CAPVIEW_OUT set "CAPVIEW_OUT=build\CapView.exe"

rem Frame generation and scaling shaders become C headers (fxc ships with the Windows SDK).
call :shader CSLumaColor cs_5_0 CSLuma framegen /DFROM_COLOR || exit /b 1
call :shader CSLuma cs_5_0 CSLuma || exit /b 1
call :shader CSDetail cs_5_0 CSDetail || exit /b 1
call :shader CSTint cs_5_0 CSTint || exit /b 1
call :shader CSFlow cs_5_0 CSFlow || exit /b 1
call :shader CSFlowFine cs_5_0 CSFlow framegen /DFINE || exit /b 1
call :shader CSMoving cs_5_0 CSMoving || exit /b 1
call :shader CSBroken cs_5_0 CSBroken || exit /b 1
call :shader CSSettle cs_5_0 CSSettle || exit /b 1
call :shader CSCover cs_5_0 CSCover || exit /b 1
call :shader CSAgree cs_5_0 CSAgree || exit /b 1
call :shader CSAgreeFine cs_5_0 CSAgree framegen /DFINE || exit /b 1
call :shader CSMedian cs_5_0 CSMedian || exit /b 1
call :shader CSMedianMid cs_5_0 CSMedian framegen /DMID || exit /b 1
call :shader CSTrust cs_5_0 CSTrust || exit /b 1
call :shader CSPull cs_5_0 CSPull || exit /b 1
call :shader CSPick cs_5_0 CSPick || exit /b 1
call :shader CSGuess cs_5_0 CSGuess || exit /b 1
call :shader CSPlane cs_5_0 CSPlane || exit /b 1
call :shader CSGround cs_5_0 CSGround framegen /DFINE || exit /b 1
call :shader CSCount cs_5_0 CSCount || exit /b 1
call :shader CSMenu cs_5_0 CSMenu || exit /b 1
call :shader CSBlocks cs_5_0 CSBlocks || exit /b 1
call :shader CSLines cs_5_0 CSLines || exit /b 1
call :shader CSLayers cs_5_0 CSLayers || exit /b 1
call :shader CSWindow cs_5_0 CSWindow || exit /b 1
call :shader CSBars cs_5_0 CSBars || exit /b 1
call :shader CSChoose cs_5_0 CSChoose || exit /b 1
call :shader CSSmooth cs_5_0 CSSmooth || exit /b 1
call :shader CSCheck cs_5_0 CSCheck framegen /DFINE || exit /b 1
call :shader CSCut cs_5_0 CSCut || exit /b 1
call :shader CSSplat cs_5_0 CSSplat || exit /b 1
call :shader CSResolve cs_5_0 CSResolve || exit /b 1
call :shader VSFull vs_5_0 VSFull || exit /b 1
call :shader PSWarp ps_5_0 PSWarp || exit /b 1
call :shader CSLook cs_5_0 CSLook || exit /b 1
call :shader CSLeanFirst cs_5_0 CSLean framegen /DFIRST || exit /b 1
call :shader CSLean cs_5_0 CSLean || exit /b 1
call :shader CSLeanLast cs_5_0 CSLean framegen /DLAST || exit /b 1
call :shader PSBlend ps_5_0 PSBlend || exit /b 1
call :shader PSUpscale ps_4_0 PSUpscale enhance || exit /b 1
call :shader PSSharpen ps_4_0 PSSharpen enhance || exit /b 1
call :shader PSShrink ps_4_0 PSShrink enhance || exit /b 1
call :shader CSNetFirst cs_5_0 CSNet neural /DFIRST || exit /b 1
call :shader CSNet cs_5_0 CSNet neural || exit /b 1
call :shader CSNetLast cs_5_0 CSNet neural /DLAST || exit /b 1
if "%1"=="shaders" exit /b 0

rc /nologo /i src /fo build\app.res src\app.rc || exit /b 1
cl /nologo /std:c++17 /utf-8 /O2 /MT /EHsc /W3 /DUNICODE /D_UNICODE /Ibuild /Fo:build\ /Fe:"%CAPVIEW_OUT%" ^
  src\main.cpp src\ui.cpp src\video.cpp src\jpeg.cpp src\recorder.cpp src\audio.cpp src\renderer.cpp src\framegen.cpp src\neural.cpp src\settings.cpp src\util.cpp build\app.res ^
  /link /SUBSYSTEM:WINDOWS /MANIFEST:NO ^
  mfplat.lib mf.lib mfreadwrite.lib mfuuid.lib d3d11.lib dxgi.lib d3dcompiler.lib d2d1.lib dwrite.lib windowscodecs.lib ^
  ole32.lib user32.lib gdi32.lib shell32.lib avrt.lib cfgmgr32.lib dwmapi.lib || exit /b 1
echo Built %CAPVIEW_OUT%
exit /b 0

rem :shader <name> <target> <entry point> [file, default framegen] [extra switch]
:shader
set "SRC=%4"
if "%4"=="" set "SRC=framegen"
fxc /nologo /O3 /T %2 /E %3 %5 /Vn fx_%1 /Fh build\fx_%1.h src\%SRC%.hlsl >build\fx_%1.log 2>&1 && exit /b 0
type build\fx_%1.log
exit /b 1
