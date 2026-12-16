param([Parameter(Mandatory=$true)][string]$LoopGTRoot)
$ErrorActionPreference='Stop'
$root=(Resolve-Path -LiteralPath $LoopGTRoot).Path
$pin=(Get-Content -LiteralPath (Join-Path $PSScriptRoot 'lean-toolchain') -Raw).Trim()
if ((Get-Content -LiteralPath (Join-Path $root 'lean-toolchain') -Raw).Trim() -ne $pin) { throw 'LoopGT toolchain mismatch' }
$manifest=Get-Content -Raw (Join-Path $root 'lake-manifest.json') | ConvertFrom-Json
$mathlib=@($manifest.packages | Where-Object name -eq 'mathlib')
if ($mathlib.Count -ne 1 -or $mathlib[0].rev -ne 'fc4f59e577feb1a4956671bc04ac18aaaf8cd842') { throw 'Mathlib revision mismatch' }
$build=Join-Path ([IO.Path]::GetTempPath()) ('singlepeer-olean-' + [guid]::NewGuid().ToString('N'))
[void](New-Item -ItemType Directory -Path (Join-Path $build 'LoopGT/Domains/SinglePeer') -Force)
$paths=@($build, (Join-Path $root '.lake/build/lib/lean')) + @(Get-ChildItem (Join-Path $root '.lake/packages') -Directory | ForEach-Object {Join-Path $_.FullName '.lake/build/lib/lean'} | Where-Object {Test-Path -LiteralPath $_})
Get-ChildItem -LiteralPath (Join-Path $root '.lake/build/lib/lean/LoopGT') -Filter 'Core.*' -File | Copy-Item -Destination (Join-Path $build 'LoopGT')
$prior=$env:LEAN_PATH
try {
  $env:LEAN_PATH=$paths -join [IO.Path]::PathSeparator
  & lean "+$pin" --version
  if ($LASTEXITCODE) { throw 'Lean launch failed' }
  foreach ($name in 'LoopGT/Domains/SinglePeer/Setup','LoopGT/Domains/SinglePeer/Statements','LoopGT/Domains/SinglePeer/Proofs','LoopGT/Domains/SinglePeer/Claims/WidthShrinkage','LoopGT/Domains/SinglePeer/Claims/WidthShrinkage/Proof','LoopGT/Domains/SinglePeer') {
    [void](New-Item -ItemType Directory -Path (Split-Path (Join-Path $build "$name.olean") -Parent) -Force)
    & lean "+$pin" -R $PSScriptRoot -o (Join-Path $build "$name.olean") (Join-Path $PSScriptRoot "$name.lean")
    if ($LASTEXITCODE) { throw "Compilation failed for $name" }
  }
  $axiomReport=@(& lean "+$pin" -R $PSScriptRoot (Join-Path $PSScriptRoot 'Check.lean') 2>&1)
  if ($LASTEXITCODE) { throw ($axiomReport -join [Environment]::NewLine) }
  $expected=@('familyNonempty','schurGain_proof','peerBound_proof','WidthShrinkage.widthShrinkage')
  foreach ($target in $expected) {
    $item=@($axiomReport | Where-Object { "$_".StartsWith("'LoopGT.SinglePeer.$target' depends on axioms:") })
    if ($item.Count -ne 1 -or $item[0] -notmatch '\[([^\]]*)\]') { throw "Missing axiom report: $target" }
    $used=@($Matches[1] -split ', ' | Where-Object { $_ -notin 'propext','Classical.choice','Quot.sound' })
    if ($used.Count) { throw "Unexpected axioms in $target : $used" }
  }
  $axiomReport
} finally {
  $env:LEAN_PATH=$prior
  $parent=[IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
  if ([IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($build)) -eq $parent -and [IO.Path]::GetFileName($build) -match '^singlepeer-olean-[0-9a-f]{32}$') {
    Remove-Item -LiteralPath $build -Recurse -Force
  }
}
