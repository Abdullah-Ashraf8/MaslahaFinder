<#
.SYNOPSIS
    Builds and verifies the standalone Windows executable dist\MaslahaFinder.exe.

.DESCRIPTION
    Reproducible Windows build pipeline for MaslahaFinder (Issue #20):
      1. Enforces UTF-8 encoding and resolves the active Python 3.12+ environment.
      2. Verifies required bundled corpus, dictionary, and Cairo font assets.
      3. Runs architectural layer-purity checks and headless pytest (unless -SkipTests).
      4. Cleans previous build outputs and runs `pyinstaller MaslahaFinder.spec`.
      5. Reports exact binary size and SHA-256 digest.
      6. Optionally benchmarks cold and warm launch times outside the repo (-MeasureStartup).
#>

[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$MeasureStartup
)

Set-StrictMode -Version Latest;
$ErrorActionPreference = "Stop";

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8;
$OutputEncoding = [System.Text.Encoding]::UTF8;
$env:PYTHONUTF8 = "1";
$env:PYTHONIOENCODING = "utf-8";

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path;
Set-Location $ProjectRoot;

function Write-Step {
    param([string]$Message)
    Write-Host "`n==> $Message" -ForegroundColor Cyan;
}

# ---------------------------------------------------------------------------
# 1. Resolve Python interpreter & verify PyInstaller
# ---------------------------------------------------------------------------
Write-Step "[1/5] Resolving Python environment";

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe";
if (Test-Path $VenvPython) {
    $PythonExe = $VenvPython;
} else {
    $PythonCmd = Get-Command python -ErrorAction SilentlyContinue;
    if (-not $PythonCmd) {
        throw "Python was not found in .venv\Scripts\python.exe or on PATH.";
    }
    $PythonExe = $PythonCmd.Source;
}

$PyVersion = & $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}'); sys.exit(0 if sys.version_info >= (3, 12) else 1)";
if ($LASTEXITCODE -ne 0) {
    throw "Python 3.12 or newer is required (detected: $PyVersion).";
}
Write-Host "Using Python $PyVersion at: $PythonExe";

$PyInstallerVersion = & $PythonExe -m PyInstaller --version;
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller is not installed in '$PythonExe'. Run: pip install -r requirements-dev.txt";
}
Write-Host "Using PyInstaller $PyInstallerVersion";

# ---------------------------------------------------------------------------
# 2. Verify mandatory source & bundled asset paths
# ---------------------------------------------------------------------------
Write-Step "[2/5] Verifying source and bundled resource integrity";

$RequiredPaths = @(
    "main.py",
    "MaslahaFinder.spec",
    "data\corpus\procedures.json",
    "data\corpus\doc_taxonomy.json",
    "data\dictionaries\stopwords_ar.txt",
    "data\dictionaries\stopwords_en.txt",
    "data\dictionaries\franco_map.json",
    "data\dictionaries\synonyms.json",
    "data\dictionaries\stem_exceptions.txt",
    "data\dictionaries\fonts\Cairo-Regular.ttf"
);

foreach ($RelPath in $RequiredPaths) {
    $FullPath = Join-Path $ProjectRoot $RelPath;
    if (-not (Test-Path $FullPath)) {
        throw "Required file missing before build: $RelPath";
    }
}
Write-Host "All $($RequiredPaths.Count) required entry, spec, corpus, dictionary, and font files verified.";

# ---------------------------------------------------------------------------
# 3. Layer-purity gate & headless pytest verification
# ---------------------------------------------------------------------------
Write-Step "[3/5] Running layer-purity check and test suite";

$ForbiddenMatches = Select-String -Path "core\*.py", "retrieval\*.py" -Pattern "^\s*(import|from)\s+(PySide6|pyqtgraph)\b" -ErrorAction SilentlyContinue;
if ($ForbiddenMatches) {
    $ForbiddenMatches | ForEach-Object { Write-Error "$($_.Path):$($_.LineNumber): $($_.Line)" };
    throw "Layer-purity violation: PySide6/pyqtgraph imports are forbidden in core/ and retrieval/.";
}
Write-Host "Layer-purity check passed (zero UI imports in core/ or retrieval/).";

if (-not $SkipTests) {
    $PreviousPlatform = $env:QT_QPA_PLATFORM;
    try {
        $env:QT_QPA_PLATFORM = "offscreen";
        & $PythonExe -m pytest -v;
        if ($LASTEXITCODE -ne 0) {
            throw "pytest failed with exit code $LASTEXITCODE. Aborting packaging.";
        }
    } finally {
        if ($null -eq $PreviousPlatform) {
            Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue;
        } else {
            $env:QT_QPA_PLATFORM = $PreviousPlatform;
        }
    }
} else {
    Write-Host "Skipping pytest (-SkipTests specified)." -ForegroundColor Yellow;
}

# ---------------------------------------------------------------------------
# 4. Clean previous artifacts and build dist\MaslahaFinder.exe
# ---------------------------------------------------------------------------
Write-Step "[4/5] Building standalone dist\MaslahaFinder.exe via MaslahaFinder.spec";

$BuildDir = Join-Path $ProjectRoot "build";
$DistDir = Join-Path $ProjectRoot "dist";
$ExePath = Join-Path $DistDir "MaslahaFinder.exe";

if (Test-Path $BuildDir) {
    Remove-Item -Recurse -Force $BuildDir;
}
if (Test-Path $ExePath) {
    Remove-Item -Force $ExePath;
}

$BuildTimer = [System.Diagnostics.Stopwatch]::StartNew();
& $PythonExe -m PyInstaller --noconfirm --clean MaslahaFinder.spec;
$BuildExitCode = $LASTEXITCODE;
$BuildTimer.Stop();

if ($BuildExitCode -ne 0) {
    throw "PyInstaller failed with exit code $BuildExitCode.";
}
if (-not (Test-Path $ExePath)) {
    throw "Build completed without errors, but dist\MaslahaFinder.exe was not created.";
}

$ExeItem = Get-Item $ExePath;
$SizeBytes = $ExeItem.Length;
$SizeMB = [Math]::Round($SizeBytes / 1MB, 2);
$Sha256 = (Get-FileHash -Path $ExePath -Algorithm SHA256).Hash;

Write-Host ("Build succeeded in {0:N2} s" -f $BuildTimer.Elapsed.TotalSeconds) -ForegroundColor Green;
Write-Host "Output binary : $ExePath";
Write-Host "Binary size   : $SizeMB MB ($SizeBytes bytes)";
Write-Host "SHA-256       : $Sha256";

# ---------------------------------------------------------------------------
# 5. Optional isolated cold/warm startup measurement outside the repository
# ---------------------------------------------------------------------------
Write-Step "[5/5] Post-build verification";

if ($MeasureStartup) {
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss";
    $SandboxDir = Join-Path $env:TEMP "MaslahaFinder_Verify_$Stamp";
    $SandboxExe = Join-Path $SandboxDir "MaslahaFinder.exe";
    $SandboxAppData = Join-Path $SandboxDir "AppData";

    New-Item -ItemType Directory -Path $SandboxDir -Force | Out-Null;
    New-Item -ItemType Directory -Path $SandboxAppData -Force | Out-Null;
    Copy-Item -Path $ExePath -Destination $SandboxExe -Force;

    $PrevUserDir = $env:MASLAHAFINDER_USER_DATA_DIR;
    try {
        $env:MASLAHAFINDER_USER_DATA_DIR = $SandboxAppData;

        function Measure-SingleLaunch {
            param([string]$Label)
            $Sw = [System.Diagnostics.Stopwatch]::StartNew();
            $Proc = Start-Process -FilePath $SandboxExe -WorkingDirectory $SandboxDir -PassThru;
            try {
                while (-not $Proc.HasExited -and $Proc.MainWindowHandle -eq 0 -and $Sw.Elapsed.TotalSeconds -lt 30) {
                    Start-Sleep -Milliseconds 100;
                    $Proc.Refresh();
                }
                $Sw.Stop();
                if ($Proc.HasExited) {
                    throw "$Label launch exited unexpectedly with code $($Proc.ExitCode).";
                }
                Write-Host ("{0} launch (main window ready): {1:N2} s" -f $Label, $Sw.Elapsed.TotalSeconds);
            } finally {
                if (-not $Proc.HasExited) {
                    Stop-Process -Id $Proc.Id -Force -ErrorAction SilentlyContinue;
                    $Proc.WaitForExit(3000) | Out-Null;
                }
            }
        }

        Measure-SingleLaunch -Label "Cold";
        Measure-SingleLaunch -Label "Warm";

        $CacheFile = Join-Path $SandboxAppData "index_cache.json";
        if (Test-Path $CacheFile) {
            $CacheKB = [Math]::Round((Get-Item $CacheFile).Length / 1KB, 1);
            Write-Host "Verified index_cache.json persisted outside repo ($CacheKB KB).";
        } else {
            Write-Warning "index_cache.json was not found in $SandboxAppData after launch.";
        }
    } finally {
        if ($null -eq $PrevUserDir) {
            Remove-Item Env:MASLAHAFINDER_USER_DATA_DIR -ErrorAction SilentlyContinue;
        } else {
            $env:MASLAHAFINDER_USER_DATA_DIR = $PrevUserDir;
        }
        Remove-Item -Recurse -Force $SandboxDir -ErrorAction SilentlyContinue;
    }
} else {
    Write-Host "Tip: Run '.\build.ps1 -MeasureStartup' to benchmark cold/warm launch times outside the repo.";
}