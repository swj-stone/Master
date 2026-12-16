param([string]$LoopGTRoot = 'tmp/gt-local', [string]$Receipt)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $LoopGTRoot).Path
$pin = 'leanprover/lean4:v4.36.0'
$revision = 'fc4f59e577feb1a4956671bc04ac18aaaf8cd842'
$manifest = Get-Content -Raw -LiteralPath (Join-Path $root 'lake-manifest.json') | ConvertFrom-Json
$mathlib = @($manifest.packages | Where-Object name -eq mathlib)
if ($mathlib.Count -ne 1 -or $mathlib[0].rev -ne $revision -or
    (Get-Content -Raw -LiteralPath (Join-Path $root 'lean-toolchain')).Trim() -ne $pin) {
    throw 'Expected the pinned Lean and Mathlib versions in the local LoopGT environment'
}
$proof = Join-Path $PSScriptRoot 'WidthBounds.lean'
$previous = $env:LEAN_PATH
try {
    $libraries = Get-ChildItem -LiteralPath (Join-Path $root '.lake/packages') -Directory |
        ForEach-Object { Join-Path $_.FullName '.lake/build/lib/lean' } |
        Where-Object { Test-Path -LiteralPath $_ }
    $env:LEAN_PATH = $libraries -join [IO.Path]::PathSeparator
    $version = & lean "+$pin" --version
    if ($LASTEXITCODE) { throw 'Lean version check failed' }
    $output = @(& lean "+$pin" -j1 -R $PSScriptRoot $proof 2>&1 | ForEach-Object { "$_" })
    $output
    if ($LASTEXITCODE) { throw 'Width proof failed' }
    foreach ($name in 'weight_mono','square_growth','enclosure','tight_enclosure','width_eq','exclude_tail') {
        $line = @($output | Where-Object { $_.StartsWith("'AdaptivePeers.$name' depends on axioms:") })
        if ($line.Count -ne 1 -or $line[0] -notmatch '\[([^\]]*)\]') { throw "Missing check for $name" }
        $bad = @($Matches[1] -split ', ' | Where-Object { $_ -notin 'propext','Classical.choice','Quot.sound' })
        if ($bad.Count) { throw "Unexpected axioms for $name" }
    }
    if ($Receipt) {
        [ordered]@{
            lean = $version
            mathlib_commit = $revision
            proof_sha256 = (Get-FileHash -LiteralPath $proof).Hash.ToLowerInvariant()
            axioms = $output
        } | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $Receipt -Encoding utf8
    }
} finally {
    $env:LEAN_PATH = $previous
}
