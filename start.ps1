$ErrorActionPreference = 'Stop'
$labRoot = $PSScriptRoot
$labVenv = Join-Path $labRoot '.venv\Scripts\python.exe'
$labEmbedded = Join-Path (Split-Path $labRoot -Parent) 'ComfyUI_windows_portable_nvidia\ComfyUI_windows_portable\python_embeded\python.exe'
if (Test-Path -LiteralPath $labVenv) { $labPython = $labVenv }
elseif (Test-Path -LiteralPath $labEmbedded) { $labPython = $labEmbedded }
else { $labPython = 'python' }
& $labPython (Join-Path $labRoot 'run.py') app
