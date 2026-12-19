param([string]$Version = "")

$ErrorActionPreference = "Stop"
$project = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$versionSource = Join-Path $project "code\safi_version.py"
$versionLine = Select-String -LiteralPath $versionSource `
    -Pattern '^RELEASE_VERSION = "(V[0-9]+\.[0-9]+(?:\.[0-9]+)?)"$'
if ($null -eq $versionLine) {
    throw "Cannot read RELEASE_VERSION from $versionSource"
}
$sourceVersion = $versionLine.Matches[0].Groups[1].Value
if ([string]::IsNullOrWhiteSpace($Version)) {
    $Version = $sourceVersion
} elseif ($Version -ne $sourceVersion) {
    throw "Requested $Version but code declares $sourceVersion"
}
$release = [System.IO.Path]::GetFullPath((Join-Path $project "release\$Version"))
$stage = [System.IO.Path]::GetFullPath((Join-Path $release "source_stage"))

foreach ($path in @($release, $stage)) {
    if (-not $path.StartsWith($project, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Unsafe release path: $path"
    }
}
if (Test-Path -LiteralPath $release) {
    Remove-Item -LiteralPath $release -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $stage | Out-Null

$folders = @("code", "docs", "matlab", "matlab_fast", "packaging")
$skipDirs = @("__pycache__", "fig_out", "smoke_out", "data_output")
$skipFiles = @("*.pyc", "*.npy", "*.npz", "pttio2.json", "_safi_run_config.json",
    "safi_gui_settings*.json", "safi_recent_projects.json", "safi_timing_history.json",
    "safi_step_status.json")
# The committed files only (git ls-files): copying the folders also packed what
# else sat in them -- tool caches, settings backups, diagnostics, and the GPL
# ThunderSTORM FormulaParser.java .gitignore keeps out (V3.2's first pass: 35
# files). Without git the folders are copied as before, those kinds excluded.
# git writes UTF-8 paths; Windows PowerShell reads native output in the OEM
# code page unless told otherwise, which garbles the Chinese file names.
$gitOk = $false
$previousEncoding = [Console]::OutputEncoding
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $tracked = & git -C $project ls-files -z -- @folders 2>$null
    $gitOk = ($LASTEXITCODE -eq 0) -and ($null -ne $tracked)
} catch {
    $gitOk = $false
} finally {
    [Console]::OutputEncoding = $previousEncoding
}
if ($gitOk) {
    $copied = 0
    foreach ($relative in ((@($tracked) -join "") -split "`0")) {
        if ([string]::IsNullOrEmpty($relative)) { continue }
        $parts = $relative -split "/"
        if (@($parts | Where-Object { $skipDirs -contains $_ }).Count -gt 0) { continue }
        $leaf = $parts[-1]
        if (@($skipFiles | Where-Object { $leaf -like $_ }).Count -gt 0) { continue }
        $src = Join-Path $project ($relative -replace "/", "\")
        if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { continue }
        $dst = Join-Path $stage ($relative -replace "/", "\")
        New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
        Copy-Item -LiteralPath $src -Destination $dst
        $copied++
    }
    if ($copied -eq 0) { throw "git listed no files to package" }
} else {
    foreach ($name in $folders) {
        $src = Join-Path $project $name
        $dst = Join-Path $stage $name
        robocopy $src $dst /E /NFL /NDL /NJH /NJS /NP `
            /XD __pycache__ fig_out smoke_out data_output .pytest_cache .ruff_cache .zcode .claude .repo_memory `
            /XF *.pyc *.npy *.npz pttio2.json _safi_run_config.json safi_gui_settings.json `
            safi_recent_projects.json safi_timing_history.json safi_step_status.json `
            FormulaParser.java iQpalm_gui_settings.mat | Out-Null
        if ($LASTEXITCODE -gt 7) { throw "robocopy failed for ${name}: $LASTEXITCODE" }
    }
}
foreach ($name in @("README.md", "VERSION.md", "PROJECT.md", "ROADMAP.md", "DECISIONS.md", "STATUS.md")) {
    $src = Join-Path $project $name
    if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination $stage }
}
$reportName = (-join @([char]0x8F6F, [char]0x4EF6, [char]0x4F7F,
    [char]0x7528, [char]0x62A5, [char]0x544A)) + ".md"
$report = Join-Path $project $reportName
if (-not (Test-Path -LiteralPath $report -PathType Leaf)) {
    throw "Missing usage report: $report"
}
Copy-Item -LiteralPath $report -Destination $stage

$sourceZip = Join-Path $release "SAFI-$Version-source.zip"
$windowsZip = Join-Path $release "SAFI-$Version-Windows-x64.zip"
$auditName = $Version.Replace(".", "_") + "_AUDIT.md"
$auditSource = Join-Path $project "verification\$auditName"
# the build of this version (build_windows.ps1's default output), not a fixed one
$windowsDir = Join-Path $project ("verification\" + $Version.ToLower().Replace(".", "_") + "\windows_build\dist\SAFI")
if (-not (Test-Path -LiteralPath (Join-Path $windowsDir "SAFI.exe") -PathType Leaf)) {
    throw "Build SAFI.exe before creating a release"
}
Copy-Item -LiteralPath $auditSource -Destination (Join-Path $stage $auditName)
Copy-Item -LiteralPath $auditSource -Destination (Join-Path $windowsDir "_internal\docs\$auditName")
$parameterGuides = @(Get-ChildItem -LiteralPath $project -File -Filter "SAFI*.md")
if ($parameterGuides.Count -ne 1) {
    throw "Expected exactly one SAFI parameter guide, found $($parameterGuides.Count)"
}
Copy-Item -LiteralPath $parameterGuides[0].FullName `
    -Destination (Join-Path $windowsDir "_internal\docs")
Copy-Item -LiteralPath $parameterGuides[0].FullName -Destination $stage
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $sourceZip -CompressionLevel Optimal
Compress-Archive -Path $windowsDir -DestinationPath $windowsZip -CompressionLevel Optimal
Copy-Item -LiteralPath $auditSource -Destination (Join-Path $release $auditName)

Remove-Item -LiteralPath $stage -Recurse -Force
$hashFiles = @($sourceZip, $windowsZip, (Join-Path $release $auditName))
$lines = foreach ($file in $hashFiles) {
    $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $([System.IO.Path]::GetFileName($file))"
}
Set-Content -LiteralPath (Join-Path $release "SHA256SUMS.txt") -Value $lines -Encoding ascii
Get-ChildItem -LiteralPath $release -File | Select-Object Name, Length
