# Rerun after reconnecting USB. Leave unrelated Cursor servers alone.
param(
  [string] $DeviceId,
  [ValidateRange(1024, 65535)] [int] $Port = 8012,
  [switch] $Install,
  [switch] $Stop
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$backend = Join-Path $root 'backend'
$python = Join-Path $backend '.venv\Scripts\python.exe'
$logs = Join-Path $backend 'outputs'
$pidFile = Join-Path $logs "usb-$Port.pid"
$base = "http://127.0.0.1:$Port"
if ($Stop) {
  if (Test-Path -LiteralPath $pidFile) {
    $serverId = [int](Get-Content -LiteralPath $pidFile -Raw)
    $server = Get-CimInstance Win32_Process -Filter "ProcessId=$serverId"
    if ($server -and $server.CommandLine -like "*-m uvicorn app.main:app --host 127.0.0.1 --port $Port*") {
      Stop-Process -Id $serverId
    }
    Remove-Item -LiteralPath $pidFile
  }
  return
}
if (!(Test-Path -LiteralPath $python)) { throw 'Set up backend\.venv first. See backend\SHRIMP_ANALYSIS.md.' }
$adb = (Get-Command adb.exe -ErrorAction SilentlyContinue).Source
if (!$adb) { $adb = Join-Path $env:LOCALAPPDATA 'Android\Sdk\platform-tools\adb.exe' }
if (!$DeviceId) {
  $devices = @(& $adb devices | ForEach-Object { if ($_ -match '^(\S+)\s+device$') { $Matches[1] } })
  if ($devices.Count -ne 1) { throw 'Connect one Android phone, allow USB debugging, or specify -DeviceId.' }
  $DeviceId = $devices[0]
}
function Get-AquaScanStatus {
  try { Invoke-RestMethod "$base/api/shrimp/status" -TimeoutSec 3 } catch { $null }
}
$status = Get-AquaScanStatus
if (!$status) {
  New-Item -ItemType Directory -Force -Path $logs | Out-Null
  # Use the small ONNX fish model so RAM remains available for YOLO on CPU.
  if (!$env:AQUASCAN_MODEL_PREFERENCE) { $env:AQUASCAN_MODEL_PREFERENCE = 'onnx' }
  $torchGate = Join-Path $HOME '.cache\torch\hub\checkpoints\mobilenet_v3_large-5c1a4163.pth'
  if (!$env:AQUASCAN_FISH_GATE_TORCH_WEIGHTS -and (Test-Path -LiteralPath $torchGate)) {
    $env:AQUASCAN_FISH_GATE_TORCH_WEIGHTS = $torchGate
  }
  $env:YOLO_OFFLINE = '1'
  $env:YOLO_AUTOINSTALL = '0'
  $env:AQUASCAN_SHRIMP_PRELOAD = '1'
  if (!$env:AQUASCAN_SHRIMP_NORMALIZE_PHONE) { $env:AQUASCAN_SHRIMP_NORMALIZE_PHONE = '1' }
  if (!$env:AQUASCAN_SHRIMP_TIMEOUT_SECONDS) { $env:AQUASCAN_SHRIMP_TIMEOUT_SECONDS = '220' }
  if (!$env:AQUASCAN_ALLOW_EMBEDDING_DOWNLOAD) { $env:AQUASCAN_ALLOW_EMBEDDING_DOWNLOAD = '0' }
  $errLog = Join-Path $logs "usb-$Port.err.log"
  $process = Start-Process -FilePath $python -WorkingDirectory $backend -WindowStyle Hidden -PassThru `
    -ArgumentList @('-m','uvicorn','app.main:app','--host','127.0.0.1','--port',"$Port") `
    -RedirectStandardOutput (Join-Path $logs "usb-$Port.log") -RedirectStandardError $errLog
  for ($i = 0; $i -lt 120 -and !$process.HasExited; $i++) {
    Start-Sleep -Seconds 1
    $status = Get-AquaScanStatus
    if ($status) { break }
  }
  if (!$status -or $process.HasExited) { throw "AquaScan could not start. Check $errLog." }
  $listener = Get-NetTCPConnection -LocalPort $Port -LocalAddress 127.0.0.1 -State Listen
  $listener.OwningProcess | Set-Content -LiteralPath $pidFile
}
if (!$status.yolo11 -or !$status.confidence_threshold) { throw "An older server is using $Port. Choose another -Port." }
& $adb -s $DeviceId reverse tcp:8000 "tcp:$Port"
if ($LASTEXITCODE -ne 0) { throw 'USB port forwarding failed.' }
$health = Invoke-RestMethod "$base/health" -TimeoutSec 10
Write-Host "USB 8000 -> $base. Fish: $($health.backend). Shrimp: $($status.yolo11.state), threshold $($status.confidence_threshold)."
if (!$status.ready) { Write-Warning $status.message }
if ($Install) {
  Push-Location $root
  try {
    $abi = (& $adb -s $DeviceId shell getprop ro.product.cpu.abi).Trim()
    $target = switch ($abi) {
      'arm64-v8a' { 'android-arm64' }
      'armeabi-v7a' { 'android-arm' }
      'x86_64' { 'android-x64' }
      default { throw "Unsupported phone architecture: $abi" }
    }
    & flutter build apk --debug --target-platform $target --dart-define=AQUASCAN_BACKEND_URL=http://127.0.0.1:8000
    if ($LASTEXITCODE -ne 0) { throw 'Flutter build failed.' }
    & $adb -s $DeviceId install -r (Join-Path $root 'build\app\outputs\flutter-apk\app-debug.apk')
    if ($LASTEXITCODE -ne 0) { throw 'Could not update the installed app. Existing data was left intact.' }
  } finally { Pop-Location }
}
& $adb -s $DeviceId shell am start -n com.example.aquaculture/.MainActivity
if ($LASTEXITCODE -ne 0) { throw 'App launch failed. Use -Install for the first run.' }
