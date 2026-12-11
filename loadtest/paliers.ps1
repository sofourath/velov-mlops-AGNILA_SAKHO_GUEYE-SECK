param(
    [string]$Url = "http://localhost:8000",
    [int]$Duration = 120,
    [string]$RunName = ""
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($RunName)) {
    $RunName = "local-" + (Get-Date -Format "yyyyMMdd-HHmmss")
}
$outDir = Join-Path $PSScriptRoot ("results\" + $RunName)
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

Write-Host "Échauffement: 10 utilisateurs pendant 1 minute..."
Remove-Item Env:\VELOV_SUMMARY_PATH -ErrorAction SilentlyContinue
python -m locust -f (Join-Path $PSScriptRoot "locustfile.py") `
    --host $Url --headless -u 10 -r 10 -t 1m --only-summary
if ($LASTEXITCODE -ne 0) { throw "Échec de l'échauffement Locust" }

foreach ($users in 10, 25, 50, 100, 150) {
    Write-Host "Palier $users utilisateurs pendant $Duration secondes..."
    $env:VELOV_SUMMARY_PATH = Join-Path $outDir "u${users}_summary.json"
    $logPath = Join-Path $outDir "u${users}.log"
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        python -m locust -f (Join-Path $PSScriptRoot "locustfile.py") `
            --host $Url --headless -u $users -r ([Math]::Min($users, 10)) `
            -t "${Duration}s" --only-summary 2>&1 | Tee-Object -FilePath $logPath
        $locustExitCode = $LASTEXITCODE
    }
    finally {
        $env:VELOV_SUMMARY_PATH = $null
        $ErrorActionPreference = $previousErrorActionPreference
    }
    if ($locustExitCode -ne 0) { throw "Échec du palier $users utilisateurs" }
    if (-not (Test-Path (Join-Path $outDir "u${users}_summary.json"))) {
        throw "Locust n'a pas produit le résumé JSON du palier $users"
    }
}

python (Join-Path $PSScriptRoot "summary.py") $outDir
if ($LASTEXITCODE -ne 0) { throw "Échec du résumé des paliers" }
