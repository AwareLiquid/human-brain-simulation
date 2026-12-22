$ErrorActionPreference = 'Continue'
$work = 'E:\GitHub\_training'
New-Item -ItemType Directory -Path "$work\logs" -Force | Out-Null
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like '*run_training.py*' }
if ($running) { exit 0 }
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '24'
$py = 'E:\GitHub\.venv\Scripts\python.exe'
$log = Join-Path $work 'logs\wrapper.log'
"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] wrapper starts" | Out-File -LiteralPath $log -Append -Encoding utf8
& $py -u "$work\run_training.py" *>> $log
"[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] wrapper exits code=$LASTEXITCODE" | Out-File -LiteralPath $log -Append -Encoding utf8
