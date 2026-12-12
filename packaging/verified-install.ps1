# Trust the expected certificate fingerprint and digest only from a separate verified channel.
param(
    [Parameter(Mandatory)][string]$Installer,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-fA-F]{40}$')][string]$SignerThumbprint,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$Sha256
)
$ErrorActionPreference = 'Stop'
$file = (Resolve-Path -LiteralPath $Installer).ProviderPath
if ([IO.Path]::GetExtension($file) -ne '.exe') { throw 'Expected an installer EXE' }
$guard = [IO.File]::Open($file, 'Open', 'Read', 'Read')
try {
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $Sha256) { throw 'Digest mismatch' }
    $signature = Get-AuthenticodeSignature -LiteralPath $file
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Thumbprint -ne $SignerThumbprint) { throw 'Untrusted installer' }
    $proc = Start-Process -FilePath $file -Wait -PassThru
    if ($proc.ExitCode -ne 0) { throw "Installer exited with $($proc.ExitCode)" }
} finally {
    $guard.Dispose()
}
