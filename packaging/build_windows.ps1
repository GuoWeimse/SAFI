param(
    [string]$OutputRoot = ""
)

$ErrorActionPreference = "Stop"
$project = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$versionLine = Select-String -LiteralPath (Join-Path $project "code\safi_version.py") `
    -Pattern '^RELEASE_VERSION = "(V[0-9]+\.[0-9]+(?:\.[0-9]+)?)"$'
if ($null -eq $versionLine) { throw "Cannot read RELEASE_VERSION" }
$version = $versionLine.Matches[0].Groups[1].Value
# default: verification\v<major>_<minor>[_<patch>]\windows_build for RELEASE_VERSION,
# the folder create_release.ps1 packs
if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $OutputRoot = "verification\" + $version.ToLower().Replace(".", "_") + "\windows_build"
}
$target = [System.IO.Path]::GetFullPath((Join-Path $project $OutputRoot))
if (-not $target.StartsWith($project, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to build outside the SAFI project: $target"
}

$work = Join-Path $target "work"
$dist = Join-Path $target "dist"
foreach ($path in @($work, $dist)) {
    $full = [System.IO.Path]::GetFullPath($path)
    if (-not $full.StartsWith($target, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Unsafe build path: $full"
    }
    if (Test-Path -LiteralPath $full) {
        Remove-Item -LiteralPath $full -Recurse -Force
    }
}
New-Item -ItemType Directory -Force -Path $target | Out-Null

Push-Location $project
try {
    python -m PyInstaller --noconfirm --clean `
        --workpath $work --distpath $dist "packaging\SAFI.spec"
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

$exe = Join-Path $dist "SAFI\SAFI.exe"
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw "Build finished without SAFI.exe: $exe"
}
$reportStem = -join @([char]0x8F6F, [char]0x4EF6, [char]0x4F7F,
    [char]0x7528, [char]0x62A5, [char]0x544A)
$report = Join-Path $project ($reportStem + ".md")
if (-not (Test-Path -LiteralPath $report -PathType Leaf)) {
    throw "Missing usage report: $report"
}
# the full report goes beside SAFI.exe as a PDF, printed from the Markdown now
# so it is never older than the build (D-075)
python (Join-Path $project "packaging\build_report_pdf.py")
if ($LASTEXITCODE -ne 0) {
    throw "Could not print the usage report to PDF (exit $LASTEXITCODE)"
}
$reportPdf = Join-Path $project ($reportStem + ".pdf")
Copy-Item -LiteralPath $reportPdf -Destination (Join-Path $dist "SAFI")
# the short user guide of this major.minor (verification\v3_2\SAFI_V3.2_<guide>.md) goes
# next to the report, as V3.1's did; a version without one ships the report alone
$majorMinor = [regex]::Match($version, '^V([0-9]+)\.([0-9]+)')
$guideName = "SAFI_V" + $majorMinor.Groups[1].Value + "." + $majorMinor.Groups[2].Value + "_" `
    + (-join @([char]0x4F7F, [char]0x7528, [char]0x8BF4, [char]0x660E)) + ".md"
$guide = Join-Path $project ("verification\v" + $majorMinor.Groups[1].Value + "_" `
    + $majorMinor.Groups[2].Value + "\" + $guideName)
if (Test-Path -LiteralPath $guide -PathType Leaf) {
    Copy-Item -LiteralPath $guide -Destination (Join-Path $dist "SAFI")
}
Write-Output $exe
