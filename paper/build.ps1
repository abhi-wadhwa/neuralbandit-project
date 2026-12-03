param([string]$Tectonic = '')

$ErrorActionPreference = 'Stop'
$paperDirectory = $PSScriptRoot
$texBinary = $Tectonic
if (-not $texBinary) {
    $foundTectonic = Get-Command tectonic -ErrorAction SilentlyContinue
    if ($foundTectonic) {
        $texBinary = $foundTectonic.Source
    } elseif ($env:LOCALAPPDATA) {
        $localTectonic = Join-Path $env:LOCALAPPDATA 'Programs/Tectonic/tectonic.exe'
        if (Test-Path -LiteralPath $localTectonic) {
            $texBinary = $localTectonic
        }
    }
}
if (-not $texBinary) {
    throw 'Tectonic was not found. Install it, add it to PATH, or pass -Tectonic with its executable path.'
}

Push-Location $paperDirectory
try {
    New-Item -ItemType Directory -Path build -Force | Out-Null
    foreach ($document in @('main', 'supplement')) {
    try {
        # Windows PowerShell can promote native stderr notices to terminating errors.
        # Let the compiler report its diagnostics, then use its actual exit code.
        $ErrorActionPreference = 'Continue'
        & $texBinary --keep-logs --keep-intermediates --outdir build "$document.tex"
        $texExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = 'Stop'
    }
    if ($texExitCode -ne 0) {
        throw "LaTeX build for $document failed with exit code $texExitCode."
    }
    }
    Copy-Item -LiteralPath 'build/main.pdf' -Destination 'neuralbandit_submission_draft.pdf' -Force
    Copy-Item -LiteralPath 'build/supplement.pdf' -Destination 'neuralbandit_supplement.pdf' -Force
    Write-Output (Join-Path $paperDirectory 'neuralbandit_submission_draft.pdf')
    Write-Output (Join-Path $paperDirectory 'neuralbandit_supplement.pdf')
} finally {
    Pop-Location
}
