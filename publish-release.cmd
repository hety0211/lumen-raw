@echo off
setlocal
cd /d "%~dp0"
echo LUMEN RAW 2.3.5 - offline checks by default.
echo Only the explicit -Publish switch enables GitHub changes, including drafts.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\publish_release.ps1" %*
set CODE=%ERRORLEVEL%
if not %CODE%==0 echo Checks or publication stopped. See the message above.
pause
exit /b %CODE%
