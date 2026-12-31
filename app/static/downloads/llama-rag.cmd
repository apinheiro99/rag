<# :
@echo off
powershell -NoProfile -ExecutionPolicy Bypass -Command "Invoke-Expression (Get-Content -LiteralPath '%~f0' -Raw)"
if errorlevel 1 pause
exit /b
#>
$ErrorActionPreference = 'Stop'
$Port = 1235
$LmHome = "$env:USERPROFILE\.lmstudio"
$Models = $env:LLAMA_MODELS_DIR
if (-not $Models -and (Test-Path "$LmHome\settings.json")) {
    $Models = (Get-Content "$LmHome\settings.json" -Raw | ConvertFrom-Json).downloadsFolder
}
if (-not $Models) { $Models = "$LmHome\models" }
# LM Studio ships the CUDA DLLs apart from llama-server.exe (usually under backends\vendor).
$Backends = "$LmHome\extensions\backends"
$Exe = $null
$Candidates = Get-ChildItem $Backends -Recurse -File -Filter llama-server.exe |
    Where-Object { $_.FullName -match 'nvidia-cuda\d+' } |
    Sort-Object { if ($_.Directory.Name -match '(\d+\.\d+\.\d+)$') { [version]$Matches[1] } else { [version]'0.0' } } -Descending
foreach ($Candidate in $Candidates) {
    $null = $Candidate.FullName -match 'nvidia-cuda(\d+)'
    $Major = $Matches[1]
    $Dirs = foreach ($Name in "cudart64_$Major.dll", "cublas64_$Major.dll") {
        $Dll = Get-ChildItem $Backends -Recurse -File -Filter $Name | Select-Object -First 1 -ExpandProperty FullName
        if (-not $Dll) { $Dll = (Get-Command $Name -ErrorAction SilentlyContinue).Source }
        if ($Dll) { Split-Path $Dll }
    }
    if (@($Dirs).Count -eq 2) {
        $env:PATH = (@($Dirs | Select-Object -Unique) + $env:PATH) -join ';'
        $Exe = $Candidate.FullName
        break
    }
}
if (-not $Exe) { throw "Nenhum llama-server com a DLL do CUDA correspondente em $Backends" }
$Home_ = "$env:LOCALAPPDATA\llama-rag"
$Public = "$Home_\public"
$Ini = "$Home_\models.ini"
$Log = "$Home_\server.log"
New-Item -ItemType Directory -Force $Public | Out-Null

foreach ($Listener in Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
    $Owner = Get-Process -Id $Listener.OwningProcess
    if ($Owner.ProcessName -ne 'llama-server') { throw "Porta $Port ocupada por $($Owner.ProcessName) (PID $($Owner.Id))." }
    Stop-Process -Id $Owner.Id -Force
    Wait-Process -Id $Owner.Id -ErrorAction SilentlyContinue
}

$Lines = Get-ChildItem $Models -Recurse -File -Filter *.gguf |
    Where-Object { $_.Name -notmatch 'mmproj|-(?!00001)\d{5}-of' } | Sort-Object BaseName -Unique |
    ForEach-Object { "[$($_.BaseName)]"; "model = $($_.FullName)"; if ($_.FullName -match 'rerank') { 'reranking = true'; 'pooling = rank'; 'embedding = true' } }
if (-not $Lines) { throw "Nenhum modelo .gguf em $Models" }
[IO.File]::WriteAllLines($Ini, [string[]]$Lines)

$Os = Get-CimInstance Win32_OperatingSystem
$Hardware = [ordered]@{
    captured_at = (Get-Date).ToString('o')
    cpu = @(Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors)
    ram_total_mib = [int]($Os.TotalVisibleMemorySize / 1KB)
    ram_free_mib = [int]($Os.FreePhysicalMemory / 1KB)
    gpu = @(nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader)
}
[IO.File]::WriteAllText("$Public\hardware.json", (ConvertTo-Json $Hardware -Depth 4))

$Server = Start-Process $Exe -WindowStyle Hidden -PassThru -ArgumentList "--models-preset `"$Ini`" --models-max 1 -ngl 99 -c 8192 -b 2048 -ub 2048 --host 0.0.0.0 --port $Port --path `"$Public`" --log-file `"$Log`""
for ($i = 0; $i -lt 60; $i++) {
    if ($Server.HasExited) { throw "O servidor fechou. Veja $Log" }
    try { Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 | Out-Null; return } catch { Start-Sleep 1 }
}
throw "O servidor nao respondeu. Veja $Log"
