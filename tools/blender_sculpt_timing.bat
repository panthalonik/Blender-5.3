@echo off
rem Starts the Blender next to this file with the sculpt timing printout switched on.
rem The times appear in this console window (lines starting with [sculpt timing]).
set BLENDER_SCULPT_TIMING=1
"%~dp0blender.exe" %*
pause
