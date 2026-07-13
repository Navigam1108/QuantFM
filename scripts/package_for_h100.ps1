[CmdletBinding()]
param(
    [string]$OutputPath = "artifacts\quantlab-h100-source.zip"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ArchivePath = Join-Path $ProjectRoot $OutputPath
$ExcludedDirectories = @(
    ".venv", ".git", ".pytest_cache", ".ruff_cache", "__pycache__", "data", "runs", "mlruns", "artifacts"
)
$ExcludedExtensions = @(".pyc", ".pyo", ".safetensors", ".pt", ".pth")

Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
if (Test-Path -LiteralPath $ArchivePath) {
    Remove-Item -LiteralPath $ArchivePath -Force
}
[System.IO.Directory]::CreateDirectory((Split-Path -Parent $ArchivePath)) | Out-Null
$archive = [System.IO.Compression.ZipFile]::Open(
    $ArchivePath,
    [System.IO.Compression.ZipArchiveMode]::Create
)
try {
    $files = Get-ChildItem -LiteralPath $ProjectRoot -Recurse -File -Force | Where-Object {
        $relative = $_.FullName.Substring($ProjectRoot.Length).TrimStart('\', '/')
        $segments = $relative -split '[\\/]'
        ($segments | Where-Object { $ExcludedDirectories -contains $_ }).Count -eq 0 -and
        $ExcludedExtensions -notcontains $_.Extension
    }
    foreach ($file in $files) {
        $relativePath = $file.FullName.Substring($ProjectRoot.Length).TrimStart('\', '/') -replace '\\', '/'
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
            $archive,
            $file.FullName,
            $relativePath,
            [System.IO.Compression.CompressionLevel]::Optimal
        ) | Out-Null
    }
}
finally {
    $archive.Dispose()
}

$hash = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
$sizeKiB = [math]::Round((Get-Item -LiteralPath $ArchivePath).Length / 1KB, 1)
Write-Host "Created $ArchivePath ($sizeKiB KiB)"
Write-Host "SHA256 $hash"
