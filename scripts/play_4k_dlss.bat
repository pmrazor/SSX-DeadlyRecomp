@echo off
rem Native Vulkan renderer at 3840x2160 with DLSS Ultra Performance (720p 3D scene, preset L).
rem Post-FX, HUD and UI render at 4K. Up to 120 fps. Needs an NVIDIA RTX GPU and an ssx.exe
rem built with -DSSX_DLSS_SDK_DIR (nvngx_dlss.dll next to it); otherwise the scene is upscaled bilinearly.
rem Expects the extracted game folder next to ssx.exe as "game" (falls back to the repo's game
rem folder when run from out\build\<preset>); edit GAME_DIR otherwise.
set "GAME_DIR=%~dp0game"
if not exist "%GAME_DIR%\default.xex" if exist "%~dp0..\..\..\game\default.xex" set "GAME_DIR=%~dp0..\..\..\game"
"%~dp0ssx.exe" --game_data_root="%GAME_DIR%" --gpu_plugin=xenos --ssx_renderer=native --ssx_resolution=2160p --ssx_native_scene_scale=1 --ssx_native_upscaler=dlss --ssx_native_dlss_preset=l --video_mode_refresh_rate=240 --ssx_render_fps=0 --fullscreen=true
