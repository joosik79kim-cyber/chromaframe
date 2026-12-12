@echo off
title ChromaFrame Optical Sender
set "PY_EXE=C:\Users\JSK\AppData\Local\Python\bin\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=python"
start "" "%PY_EXE%" "%~dp0pc_player.py" %*
