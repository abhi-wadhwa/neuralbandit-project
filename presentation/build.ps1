param([string]$Tectonic = '')
$ErrorActionPreference = 'Stop'
$texBinary = $Tectonic
if (-not $texBinary) {
    $foundTectonic = Get-Command tectonic -ErrorAction SilentlyContinue
    if ($foundTectonic) { $texBinary = $foundTectonic.Source }
    elseif ($env:LOCALAPPDATA) {
        $localTectonic = Join-Path $env:LOCALAPPDATA 'Programs/Tectonic/tectonic.exe'
        if (Test-Path -LiteralPath $localTectonic) { $texBinary = $localTectonic }
    }
}
if (-not $texBinary) { throw 'Install Tectonic or pass -Tectonic with its executable path.' }
Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Path build -Force | Out-Null
    try {
        $ErrorActionPreference = 'Continue'
        & $texBinary --keep-logs --outdir build main.tex
        $texExitCode = $LASTEXITCODE
    } finally { $ErrorActionPreference = 'Stop' }
    if ($texExitCode -ne 0) { throw "Presentation build failed with exit code $texExitCode." }
    Copy-Item -LiteralPath 'build/main.pdf' -Destination 'neuralbandit_presentation.pdf' -Force
    Write-Output (Join-Path $PSScriptRoot 'neuralbandit_presentation.pdf')
} finally { Pop-Location }
