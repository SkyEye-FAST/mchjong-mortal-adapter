$ErrorActionPreference = 'Stop'

if ($PSVersionTable.PSVersion.Major -lt 6) {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
}

$App = 'mchjong-mortal-adapter'
$Repo = if ($env:MCHJONG_REPO) { $env:MCHJONG_REPO } else { 'SkyEye-FAST/mchjong-mortal-adapter' }
$Version = if ($env:MCHJONG_VERSION) { $env:MCHJONG_VERSION } else { 'latest' }
$SourceInstall = 'uv tool install git+https://github.com/SkyEye-FAST/mchjong-mortal-adapter.git'
$NoModifyPath = $env:MCHJONG_NO_MODIFY_PATH -eq '1'

if ($env:OS -ne 'Windows_NT') {
    throw "This installer requires Windows. Install from source with: $SourceInstall"
}
try {
    $Arch = [Runtime.InteropServices.RuntimeInformation]::OSArchitecture.ToString()
} catch {
    $Arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
}
if ($Arch -notin 'X64', 'AMD64') {
    throw "No pre-built Windows bundle for $Arch. Install from source with: $SourceInstall"
}
$Target = 'windows-x64'

function Get-Download {
    param([uri]$Uri, [string]$Destination, [switch]$Optional)
    if ($Uri.IsFile) {
        if ($Optional -and -not (Test-Path -LiteralPath $Uri.LocalPath -PathType Leaf)) {
            return $false
        }
        [IO.File]::Copy($Uri.LocalPath, $Destination)
    } else {
        try {
            Invoke-WebRequest -Uri $Uri -OutFile $Destination -TimeoutSec 120 -UseBasicParsing
        } catch {
            if ($Optional -and $_.Exception.Response -and [int]$_.Exception.Response.StatusCode -in 404, 410) {
                return $false
            }
            throw
        }
    }
    return $true
}

function Add-ToUserPath {
    param([string]$Directory)
    $Normalized = $Directory.Replace('/', '\').TrimEnd('\')
    $UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    foreach ($Scope in 'User', 'Process') {
        $Current = if ($Scope -eq 'User') { $UserPath } else { $env:Path }
        $Entries = $Current -split ';' | ForEach-Object {
            [Environment]::ExpandEnvironmentVariables($_.Trim().Trim('"')).Replace('/', '\').TrimEnd('\')
        }
        if ($Normalized -notin $Entries) {
            $Updated = if ($Current) { "$Directory;$Current" } else { $Directory }
            [Environment]::SetEnvironmentVariable('Path', $Updated, $Scope)
        }
    }
}

$ArchiveName = "$App-$Target.zip"
if ($env:MCHJONG_ARCHIVE_URL) {
    $ArchiveUri = [uri]$env:MCHJONG_ARCHIVE_URL
} elseif ($Version -eq 'latest') {
    $ArchiveUri = [uri]"https://github.com/$Repo/releases/latest/download/$ArchiveName"
} else {
    $ArchiveUri = [uri]"https://github.com/$Repo/releases/download/$Version/$ArchiveName"
}
if (-not $ArchiveUri.IsAbsoluteUri -or $ArchiveUri.Scheme -notin 'http', 'https', 'file') {
    throw 'MCHJONG_ARCHIVE_URL must be an absolute HTTP, HTTPS or file URL.'
}
$AssetName = [uri]::UnescapeDataString($ArchiveUri.Segments[-1])

$InstallDir = if ($env:MCHJONG_INSTALL_DIR) {
    $env:MCHJONG_INSTALL_DIR
} else {
    Join-Path $env:LOCALAPPDATA $App
}
$InstallDir = [IO.Path]::GetFullPath($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallDir))
if ($InstallDir -eq [IO.Path]::GetPathRoot($InstallDir)) {
    throw 'Choose a dedicated install directory.'
}
$InstallDir = $InstallDir.TrimEnd([char[]]'\/')
if (-not $NoModifyPath -and $InstallDir.Contains(';')) {
    throw 'The install directory contains a semicolon. Set MCHJONG_NO_MODIFY_PATH=1 to leave PATH unchanged.'
}

$TmpDir = Join-Path ([IO.Path]::GetTempPath()) ("mchjong-install-" + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($TmpDir) | Out-Null
$Stage = $null
$Lock = $null
$KeepStage = $false

try {
    $ArchivePath = Join-Path $TmpDir $ArchiveName
    $ChecksumsPath = Join-Path $TmpDir 'SHA256SUMS.txt'

    Write-Host "Downloading $App ($Target, version=$Version)..."
    try {
        $null = Get-Download -Uri $ArchiveUri -Destination $ArchivePath
    } catch {
        throw "Failed to download $ArchiveUri ($($_.Exception.Message)). Install from source with: $SourceInstall"
    }

    $WantSha = $env:MCHJONG_SHA256
    if ($null -eq $WantSha -and $env:MCHJONG_NO_VERIFY -ne '1') {
        $ChecksumsUri = [uri]::new($ArchiveUri, 'SHA256SUMS.txt')
        if (Get-Download -Uri $ChecksumsUri -Destination $ChecksumsPath -Optional) {
            $Pattern = '^\s*(\S+)\s+\*?' + [regex]::Escape($AssetName) + '$'
            $Entries = @([IO.File]::ReadLines($ChecksumsPath) | ForEach-Object {
                if ($_ -cmatch $Pattern) { $Matches[1] }
            })
            if ($Entries.Count -ne 1) {
                throw "Expected exactly one checksum for $AssetName in SHA256SUMS.txt."
            }
            $WantSha = $Entries[0]
        } else {
            Write-Warning 'SHA256SUMS.txt not found alongside the archive.'
        }
    }
    if ($null -ne $WantSha) {
        if ($WantSha -notmatch '\A[0-9a-fA-F]{64}\z') {
            throw 'Expected a 64-digit hexadecimal SHA-256 checksum.'
        }
        $WantSha = $WantSha.ToLowerInvariant()
        $ActualSha = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($ActualSha -ne $WantSha) {
            throw "SHA-256 mismatch: expected $WantSha, got $ActualSha"
        }
        Write-Host "Verified archive SHA-256 ($ActualSha)."
    }

    $Parent = Split-Path -LiteralPath $InstallDir
    $Stage = Join-Path $Parent (".mchjong-stage-" + [guid]::NewGuid().ToString('N'))
    [IO.Directory]::CreateDirectory($Stage) | Out-Null
    $ExtractDir = Join-Path $Stage 'extract'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::ExtractToDirectory($ArchivePath, $ExtractDir)
    $Bundle = Join-Path $ExtractDir $App
    if (-not [IO.File]::Exists((Join-Path $Bundle "$App.exe"))) {
        throw "Unexpected archive layout: missing $App\$App.exe"
    }

    $LockPath = Join-Path $Parent ('.' + [IO.Path]::GetFileName($InstallDir) + '.install-lock')
    $Lock = [IO.FileStream]::new($LockPath, 'OpenOrCreate', 'Write', 'None')
    $Backup = Join-Path $Stage 'previous'
    $OldConfig = Join-Path $Backup 'adapter.toml'
    $OldRuntime = Join-Path $Backup 'runtime'
    $NewConfig = Join-Path $Bundle 'adapter.toml'
    $NewRuntime = Join-Path $Bundle 'runtime'
    $PreserveConfig = [IO.File]::Exists((Join-Path $InstallDir 'adapter.toml'))
    $PreserveRuntime = [IO.Directory]::Exists((Join-Path $InstallDir 'runtime'))
    try {
        if (Test-Path -LiteralPath $InstallDir) {
            $Existing = Get-Item -LiteralPath $InstallDir -Force
            if (-not $Existing.PSIsContainer -or ($Existing.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                throw "Install destination must be a regular directory: $InstallDir"
            }
            [IO.Directory]::Move($InstallDir, $Backup)
        }
        if ($PreserveConfig) {
            [IO.File]::Delete($NewConfig)
            [IO.File]::Move($OldConfig, $NewConfig)
        }
        if ($PreserveRuntime) {
            if ([IO.Directory]::Exists($NewRuntime)) {
                [IO.Directory]::Delete($NewRuntime, $true)
            }
            [IO.Directory]::Move($OldRuntime, $NewRuntime)
        }
        [IO.Directory]::Move($Bundle, $InstallDir)
    } finally {
        if ([IO.Directory]::Exists($Backup) -and [IO.Directory]::Exists($Bundle)) {
            $KeepStage = $true
            try {
                if ($PreserveConfig -and -not [IO.File]::Exists($OldConfig)) {
                    [IO.File]::Move($NewConfig, $OldConfig)
                }
                if ($PreserveRuntime -and -not [IO.Directory]::Exists($OldRuntime)) {
                    [IO.Directory]::Move($NewRuntime, $OldRuntime)
                }
                [IO.Directory]::Move($Backup, $InstallDir)
                $KeepStage = $false
            } catch {
                throw "Could not restore the previous install. Recovery files are in $Stage ($($_.Exception.Message))."
            }
        }
    }

    if (-not $NoModifyPath) {
        Add-ToUserPath -Directory $InstallDir
        Write-Host "Ensured $InstallDir is on the User and current-session PATH."
    }

    Write-Host "Installed $App into: $InstallDir"
    Write-Host 'Next steps:'
    Write-Host "  1. Copy $(Join-Path $InstallDir 'adapter.example.toml') to $(Join-Path $InstallDir 'adapter.toml') if it doesn't exist"
    Write-Host "  2. Place your native extensions and .onnx weights under $(Join-Path $InstallDir 'runtime')"
    $ExeLiteral = (Join-Path $InstallDir "$App.exe").Replace("'", "''")
    $ConfigLiteral = (Join-Path $InstallDir 'adapter.toml').Replace("'", "''")
    Write-Host ("  3. Run: & '{0}' --config '{1}'" -f $ExeLiteral, $ConfigLiteral)
} finally {
    if ($Lock) {
        $Lock.Dispose()
        Remove-Item -LiteralPath $LockPath -Force -ErrorAction SilentlyContinue
    }
    if ($Stage -and -not $KeepStage) {
        Remove-Item -LiteralPath $Stage -Recurse -Force -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
