param(
    [string]$LoopGTRoot = (Join-Path $PSScriptRoot '../../../tmp/gt16'),
    [string]$Lean = ''
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $LoopGTRoot).Path
$pin = 'leanprover/lean4:v4.36.0'
if ((Get-Content -Raw (Join-Path $root 'lean-toolchain')).Trim() -ne $pin) {
    throw "Expected $pin in the prepared LoopGT directory."
}
$manifest = Get-Content -Raw (Join-Path $root 'lake-manifest.json') | ConvertFrom-Json
$mathlib = @($manifest.packages | Where-Object name -eq 'mathlib')
if ($mathlib.Count -ne 1 -or $mathlib[0].rev -ne 'fc4f59e577feb1a4956671bc04ac18aaaf8cd842') {
    throw 'The Mathlib revision differs from the verified version.'
}
if (-not $Lean) {
    $elan = if ($env:ELAN_HOME) { $env:ELAN_HOME } else { Join-Path $HOME '.elan' }
    $Lean = Join-Path $elan 'toolchains/leanprover--lean4---v4.36.0/bin/lean.exe'
}
$version = (& $Lean --version) -join ' '
if ($LASTEXITCODE -or $version -notmatch '611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9') {
    throw "Unexpected compiler version $version"
}
$version
$paths = @(Get-ChildItem (Join-Path $root '.lake/packages') -Directory |
    ForEach-Object { Join-Path $_.FullName '.lake/build/lib/lean' } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Container })
if (-not $paths.Count) { throw 'No compiled dependencies in the prepared LoopGT directory.' }
$prior = $env:LEAN_PATH
try {
    $env:LEAN_PATH = $paths -join [IO.Path]::PathSeparator
    $proof = Join-Path $PSScriptRoot 'SharpWidth.lean'
    $report = @(& $Lean -DwarningAsError=true $proof)
    $report
    if ($LASTEXITCODE) { throw 'Lean did not validate SharpWidth.lean.' }
    foreach ($target in 'draws_eq', 'supportBounds', 'roundedRule', 'selectedBounds', 'attainable', 'attainedAt37') {
        $line = @($report | Where-Object { $_.StartsWith("'Occupancy.$target' depends on axioms:") })
        if ($line.Count -ne 1 -or $line[0] -notmatch '\[([^\]]+)\]$') {
            throw "Missing dependency report for $target"
        }
        $unexpected = @($Matches[1] -split ', ' | Where-Object {
            $_ -notin 'propext', 'Classical.choice', 'Quot.sound'
        })
        if ($unexpected.Count) { throw "Unexpected axioms for $target ($unexpected)" }
    }
} finally {
    $env:LEAN_PATH = $prior
}
