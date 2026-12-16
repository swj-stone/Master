param([Parameter(Mandatory=$true)][string]$LoopGTRoot, [string]$Receipt, [switch]$FixedK)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $LoopGTRoot).Path
$pin = 'leanprover/lean4:v4.36.0'
$mathlibRev = 'fc4f59e577feb1a4956671bc04ac18aaaf8cd842'
$manifest = Get-Content -LiteralPath (Join-Path $root 'lake-manifest.json') -Raw | ConvertFrom-Json
$mathlib = @($manifest.packages | Where-Object name -eq mathlib)
if ((Get-Content -LiteralPath (Join-Path $root 'lean-toolchain') -Raw).Trim() -ne $pin -or
    $mathlib.Count -ne 1 -or $mathlib[0].rev -ne $mathlibRev) { throw 'Incorrect pinned dependencies' }
$baseline = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../loopgt/lean')).Path
$domain = 'LoopGT/Domains/SinglePeer/Setup'
$setup = Join-Path $baseline "$domain.lean"
$proof = Join-Path $PSScriptRoot 'CorrelationBound.lean'
$scratch = Join-Path ([IO.Path]::GetTempPath()) ('peerbound-' + [guid]::NewGuid().ToString('N'))
$built = Join-Path $scratch "$domain.olean"
[void](New-Item -ItemType Directory -Path (Split-Path $built -Parent) -Force)
$nativeLib = Join-Path $root '.lake/build/lib/lean'
$prior = $env:LEAN_PATH
try {
  Get-ChildItem -LiteralPath (Join-Path $nativeLib 'LoopGT') -File -Filter 'Core.*' |
    Copy-Item -Destination (Join-Path $scratch 'LoopGT')
  $paths = @($scratch, $nativeLib) + @(Get-ChildItem (Join-Path $root '.lake/packages') -Directory |
    ForEach-Object { Join-Path $_.FullName '.lake/build/lib/lean' } | Where-Object { Test-Path -LiteralPath $_ })
  $env:LEAN_PATH = $paths -join [IO.Path]::PathSeparator
  $version = & lean "+$pin" --version
  if ($LASTEXITCODE) { throw 'Lean version check failed' }
  & lean "+$pin" -j1 -R $baseline -o $built $setup
  if ($LASTEXITCODE) { throw 'The archived Setup did not compile' }
  $targets = @('marginal_eq_norm_sq', 'normalized_curvature', 'gain_eq_normalized',
               'floor_le_gain', 'panel_bounds')
  if ($FixedK) {
    $bound = $proof
    & lean "+$pin" -j1 -R $PSScriptRoot -o (Join-Path $scratch 'CorrelationBound.olean') $bound | Out-Null
    if ($LASTEXITCODE) { throw 'The imported correlation bound did not compile' }
    $proof = Join-Path $PSScriptRoot 'FixedKCertificate.lean'
    $targets = @('mem_of_interval_gap', 'certified_mem', 'certified_eq')
  }
  $report = @(& lean "+$pin" -j1 -R $PSScriptRoot $proof 2>&1 | ForEach-Object { "$_" })
  if ($LASTEXITCODE) { throw ($report -join [Environment]::NewLine) }
  foreach ($name in $targets) {
    $found = @($report | Where-Object { $_.StartsWith("'SinglePeerValidation.$name' depends on axioms:") })
    if ($found.Count -ne 1 -or $found[0] -notmatch '\[([^\]]*)\]') { throw "No axiom report for $name" }
    $unknown = @($Matches[1] -split ', ' | Where-Object { $_ -notin 'propext', 'Classical.choice', 'Quot.sound' })
    if ($unknown.Count) { throw "Unexpected axioms for $name" }
  }
  $version
  $report
  if ($Receipt) {
    $record = [ordered]@{ lean = $version; mathlib_commit = $mathlibRev; exit_code = 0
      proof_sha256 = (Get-FileHash -LiteralPath $proof).Hash.ToLowerInvariant()
      archived_setup_sha256 = (Get-FileHash -LiteralPath $setup).Hash.ToLowerInvariant()
      axioms = $report
    }
    if ($FixedK) { $record.correlation_bound_sha256 = (Get-FileHash -LiteralPath $bound).Hash.ToLowerInvariant() }
    $record | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $Receipt -Encoding utf8
  }
} finally {
  $env:LEAN_PATH = $prior
  $tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
  $target = [IO.Path]::GetFullPath($scratch)
  if ([IO.Path]::GetDirectoryName($target) -eq $tempRoot -and
      [IO.Path]::GetFileName($target) -match '^peerbound-[0-9a-f]{32}$') {
    Remove-Item -LiteralPath $target -Recurse -Force
  }
}
