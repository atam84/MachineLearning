<#
.SYNOPSIS
    Installe et vérifie l'environnement du laboratoire ML/DL sous Windows 10/11.

.DESCRIPTION
    Installe Git, uv (Python 3.12), Go et Rust (rustup + Build Tools MSVC), choisit la variante
    de PyTorch (CPU, ou CUDA si un GPU NVIDIA compatible est détecté), synchronise
    l'environnement Python, compile les CLI Go et Rust, puis lance le diagnostic complet.
    Relançable sans risque : chaque étape vérifie l'existant avant d'agir.
    Compatible Windows PowerShell 5.1 et PowerShell 7. Sous Linux ou WSL2 : scripts/bootstrap.sh.

.PARAMETER Device
    auto (défaut) : CUDA si un GPU NVIDIA compatible est détecté, sinon CPU.
    cpu : forcer le CPU. cuda : échouer si aucun GPU n'est utilisable.

.PARAMETER TorchVariant
    Forcer la variante de PyTorch : cpu, cu132, cu130 ou cu126 (ignore la détection).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1 -Device cpu -DryRun
#>
[CmdletBinding()]
param(
    [ValidateSet('auto', 'cpu', 'cuda')]
    [string]$Device = 'auto',

    [ValidateSet('cpu', 'cu132', 'cu130', 'cu126')]
    [string]$TorchVariant,

    [switch]$SkipPython,
    [switch]$SkipGo,
    [switch]$SkipRust,
    [switch]$SkipBuildTools,
    [switch]$SkipChecks,
    [switch]$NoPin,
    [switch]$WithVSCode,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest est très lent sous PS 5.1 avec la barre
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$GoParent = Join-Path $env:LOCALAPPDATA 'Programs'
$GoRoot = Join-Path $GoParent 'Go'                       # Go installé sans droits administrateur
$IsArm64 = ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64')

$script:Warnings = New-Object System.Collections.Generic.List[string]
$script:Gpu = $null
$script:TorchExtra = 'cpu'
$script:VariantReason = ''
$script:DeviceSetting = 'cpu'
$script:LogFile = ''

# ----------------------------------------------------------------------------- affichage

function Write-Step([string]$Message) {
    Write-Host ''
    Write-Host "==> $Message" -ForegroundColor Cyan
}
function Write-Info([string]$Message) { Write-Host "    $Message" }
function Write-Ok([string]$Message) {
    Write-Host '    [OK] ' -ForegroundColor Green -NoNewline
    Write-Host $Message
}
function Write-WarnLine([string]$Message) {
    Write-Host '    [!!] ' -ForegroundColor Yellow -NoNewline
    Write-Host $Message
    $script:Warnings.Add($Message)
}

function Test-Command([string]$Name) {
    return [bool](Get-Command $Name -ErrorAction SilentlyContinue)
}

# ----------------------------------------------------------------------------- commandes natives

# Exécute une commande native, affiche sa sortie, lève une erreur si le code de sortie est non nul.
function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$ArgumentList = @(),
        [string]$WorkingDirectory = $Root,
        [switch]$AllowFailure
    )
    $display = ("$FilePath " + ($ArgumentList -join ' ')).Trim()
    if ($DryRun) {
        Write-Info "[dry-run] $display"
        return 0
    }
    Push-Location $WorkingDirectory
    try {
        & $FilePath @ArgumentList | Out-Host
        $code = $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
    if ($null -eq $code) { $code = 0 }
    if ($code -ne 0 -and -not $AllowFailure) {
        throw "échec (code $code) : $display"
    }
    return $code
}

# Exécute une commande native sans afficher stderr. Retourne stdout (texte) ou $null en cas d'échec.
# ErrorActionPreference passe à Continue : sous PS 5.1, rediriger stderr d'un exécutable avec
# « Stop » transforme la moindre ligne d'avertissement en erreur bloquante.
function Invoke-Quiet {
    param([string]$FilePath, [string[]]$ArgumentList = @(), [string]$WorkingDirectory = $Root)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    Push-Location $WorkingDirectory
    try {
        $out = & $FilePath @ArgumentList 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        return (($out | Out-String).Trim())
    }
    catch {
        return $null
    }
    finally {
        Pop-Location
        $ErrorActionPreference = $previous
    }
}

function ConvertTo-Version([string]$Text) {
    $clean = ($Text -replace '^go', '') -replace '[^0-9.].*$', ''
    $parts = @($clean.Split('.') | Where-Object { $_ -ne '' })
    while ($parts.Count -lt 3) { $parts += '0' }
    return [version](($parts[0..2]) -join '.')
}

function Read-Text([string]$Path) { return [IO.File]::ReadAllText($Path) }
function Write-Text([string]$Path, [string]$Text) { [IO.File]::WriteAllText($Path, $Text, $Utf8NoBom) }

# ----------------------------------------------------------------------------- PATH

function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $user = [Environment]::GetEnvironmentVariable('Path', 'User')
    $preferred = @(
        (Join-Path $env:USERPROFILE '.local\bin'),
        (Join-Path $env:USERPROFILE '.cargo\bin'),
        (Join-Path $GoRoot 'bin'),
        (Join-Path $env:USERPROFILE 'go\bin')
    )
    $parts = New-Object System.Collections.Generic.List[string]
    foreach ($p in @($preferred + ($machine -split ';') + ($user -split ';') + ($env:Path -split ';'))) {
        if ($p -and -not $parts.Contains($p)) { $parts.Add($p) }
    }
    $env:Path = ($parts -join ';')
}

function Add-UserPath([string]$Dir) {
    $user = [Environment]::GetEnvironmentVariable('Path', 'User')
    $items = @()
    if ($user) { $items = @($user -split ';' | Where-Object { $_ }) }
    if ($items -contains $Dir) { return }
    if ($DryRun) {
        Write-Info "[dry-run] PATH utilisateur : ajout de $Dir"
        return
    }
    [Environment]::SetEnvironmentVariable('Path', ((@($Dir) + $items) -join ';'), 'User')
    Write-Info "PATH utilisateur : ajout de $Dir"
}

# ----------------------------------------------------------------------------- winget

function Install-WingetPackage {
    param([string]$Id, [string]$Label, [string]$Override = '')
    if (-not (Test-Command winget)) {
        throw "winget introuvable : installe « App Installer » depuis le Microsoft Store, ou installe $Label à la main."
    }
    $wingetArgs = @('install', '--id', $Id, '--exact', '--silent',
        '--accept-package-agreements', '--accept-source-agreements', '--disable-interactivity')
    if ($Override) { $wingetArgs += @('--override', $Override) }
    $code = Invoke-Native -FilePath 'winget' -ArgumentList $wingetArgs -AllowFailure
    # 0 : installé ; -1978335189 : aucune mise à jour ; -1978335135 : déjà installé ; 3010/1641 : redémarrage
    if (@(3010, 1641) -contains $code) {
        Write-WarnLine "$Label : redémarre Windows pour terminer l'installation"
    }
    elseif (@(0, -1978335189, -1978335135) -notcontains $code) {
        throw "winget n'a pas pu installer $Label (code $code)"
    }
    Update-SessionPath
}

# ----------------------------------------------------------------------------- système

function Show-System {
    if ($env:OS -ne 'Windows_NT') {
        throw 'Ce script cible Windows. Sous Linux ou WSL2 : ./scripts/bootstrap.sh'
    }
    $caption = 'Windows'
    try { $caption = (Get-CimInstance Win32_OperatingSystem).Caption } catch { }
    Write-Info "Système : $caption ($env:PROCESSOR_ARCHITECTURE), PowerShell $($PSVersionTable.PSVersion)"
    Write-Info "Dépôt   : $Root"
    if ($Root -match 'OneDrive') {
        Write-WarnLine 'Dépôt dans OneDrive : la synchronisation de .venv et rust\target ralentit tout. Place-le plutôt dans C:\dev\ml-lab.'
    }
    $longPaths = 0
    try {
        $longPaths = (Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -ErrorAction Stop).LongPathsEnabled
    }
    catch { }
    if ($longPaths -ne 1 -and $Root.Length -gt 60) {
        Write-WarnLine "Chemin du dépôt long ($($Root.Length) caractères) sans « LongPathsEnabled » : certains paquets Python peuvent dépasser 260 caractères. Raccourcis le chemin (ex. C:\dev\ml-lab)."
    }
}

function Install-Git {
    Write-Step 'Git'
    if (Test-Command git) {
        Write-Ok (Invoke-Quiet git @('--version'))
        return
    }
    Install-WingetPackage -Id 'Git.Git' -Label 'Git'
    if (-not $DryRun -and -not (Test-Command git)) {
        throw 'git introuvable après installation : ouvre un nouveau terminal puis relance le script'
    }
}

function Install-VSCode {
    Write-Step 'Visual Studio Code'
    if (Test-Command code) {
        Write-Ok 'déjà installé'
        return
    }
    Install-WingetPackage -Id 'Microsoft.VisualStudioCode' -Label 'Visual Studio Code'
    Write-Info 'extensions conseillées : voir .vscode\extensions.json (VS Code les propose à l''ouverture du dossier)'
}

# ----------------------------------------------------------------------------- uv

function Install-Uv {
    Write-Step 'uv (Python et dépendances verrouillées)'
    Update-SessionPath
    if (Test-Command uv) {
        Write-Ok (Invoke-Quiet uv @('--version'))
        return
    }
    if ($DryRun) {
        Write-Info '[dry-run] irm https://astral.sh/uv/install.ps1 | iex'
        return
    }
    & powershell -NoProfile -ExecutionPolicy Bypass -Command 'irm https://astral.sh/uv/install.ps1 | iex' | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "l'installation de uv a échoué (code $LASTEXITCODE)" }
    Update-SessionPath
    if (-not (Test-Command uv)) { throw "uv introuvable après installation (attendu dans $env:USERPROFILE\.local\bin)" }
    Write-Ok (Invoke-Quiet uv @('--version'))
}

# ----------------------------------------------------------------------------- Go

function Install-Go {
    Write-Step 'Go'
    Update-SessionPath
    $goMod = Read-Text (Join-Path $Root 'go\go.mod')
    $min = ([regex]::Match($goMod, '(?m)^go\s+(\S+)')).Groups[1].Value
    if (Test-Command go) {
        $current = Invoke-Quiet go @('env', 'GOVERSION')
        if ($current -and (ConvertTo-Version $current) -ge (ConvertTo-Version $min)) {
            Write-Ok "$current (minimum du dépôt : $min) — $((Get-Command go).Source)"
            return
        }
        Write-Info "$current trop ancien (minimum $min) : installation de la dernière version stable"
    }
    $arch = 'amd64'
    if ($IsArm64) { $arch = 'arm64' }
    if ($DryRun) {
        Write-Info "[dry-run] téléchargement de Go (windows-$arch) depuis https://go.dev/dl/ vers $GoRoot"
        return
    }
    $releases = Invoke-RestMethod -Uri 'https://go.dev/dl/?mode=json' -UseBasicParsing
    $file = $null
    foreach ($release in $releases) {
        if (-not $release.stable) { continue }
        $file = $release.files | Where-Object { $_.os -eq 'windows' -and $_.arch -eq $arch -and $_.kind -eq 'archive' } | Select-Object -First 1
        if ($file) { break }
    }
    if (-not $file) { throw "aucune archive Go stable trouvée pour windows-$arch" }

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('ml-lab-go-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    try {
        $zip = Join-Path $tmp $file.filename
        Write-Info "téléchargement de $($file.filename)"
        Invoke-WebRequest -Uri "https://go.dev/dl/$($file.filename)" -OutFile $zip -UseBasicParsing
        $hash = (Get-FileHash -Path $zip -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($hash -ne $file.sha256) { throw "empreinte SHA-256 invalide pour $($file.filename)" }
        if (Test-Path $GoRoot) {
            if (-not (Test-Path (Join-Path $GoRoot 'VERSION'))) {
                throw "$GoRoot existe mais ne ressemble pas à une installation de Go : supprime-le à la main"
            }
            Remove-Item -Recurse -Force $GoRoot
        }
        New-Item -ItemType Directory -Force -Path $GoParent | Out-Null
        $tarExe = Join-Path $env:SystemRoot 'System32\tar.exe'
        if (Test-Path $tarExe) {
            & $tarExe -xf $zip -C $tmp
            if ($LASTEXITCODE -ne 0) { throw "extraction de $($file.filename) impossible" }
        }
        else {
            Expand-Archive -Path $zip -DestinationPath $tmp -Force
        }
        Move-Item -Path (Join-Path $tmp 'go') -Destination $GoRoot
    }
    finally {
        Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
    }
    Add-UserPath (Join-Path $GoRoot 'bin')
    Add-UserPath (Join-Path $env:USERPROFILE 'go\bin')
    Update-SessionPath
    Write-Ok "$(Invoke-Quiet (Join-Path $GoRoot 'bin\go.exe') @('version')) installé dans $GoRoot"
}

# ----------------------------------------------------------------------------- Rust

function Test-MsvcBuildTools {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path $vswhere)) { return $false }
    $component = 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64'
    if ($IsArm64) { $component = 'Microsoft.VisualStudio.Component.VC.Tools.ARM64' }
    $path = Invoke-Quiet $vswhere @('-latest', '-products', '*', '-requires', $component, '-property', 'installationPath')
    return [bool]$path
}

function Install-BuildTools {
    Write-Step 'Microsoft C++ Build Tools (éditeur de liens utilisé par Rust)'
    if (Test-MsvcBuildTools) {
        Write-Ok 'outils MSVC présents'
        return
    }
    if ($SkipBuildTools) {
        Write-WarnLine 'outils MSVC absents (-SkipBuildTools) : la compilation Rust échouera'
        return
    }
    Write-Info 'installation des Build Tools : plusieurs Go, et une fenêtre de contrôle de compte peut s''ouvrir'
    $override = '--quiet --wait --norestart --nocache --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'
    if ($IsArm64) { $override += ' --add Microsoft.VisualStudio.Component.VC.Tools.ARM64' }
    try {
        Install-WingetPackage -Id 'Microsoft.VisualStudio.BuildTools' -Label 'Build Tools 2026' -Override $override
    }
    catch {
        Write-Info "Build Tools 2026 indisponibles ($($_.Exception.Message)) : essai de la version 2022"
        Install-WingetPackage -Id 'Microsoft.VisualStudio.2022.BuildTools' -Label 'Build Tools 2022' -Override $override
    }
    if (-not $DryRun -and -not (Test-MsvcBuildTools)) {
        throw 'outils MSVC introuvables : ouvre « Visual Studio Installer », ajoute « Développement Desktop en C++ », puis relance'
    }
}

# Version de la toolchain stable : celle déjà installée, sinon celle annoncée par le canal.
function Get-RustStableVersion {
    $installed = @(([string](Invoke-Quiet rustup @('run', 'stable', 'rustc', '--version'))) -split ' ')
    if ($installed.Count -ge 2) { return $installed[1] }
    $manifest = Join-Path ([IO.Path]::GetTempPath()) 'ml-lab-channel-rust-stable.toml'
    try {
        Invoke-WebRequest -Uri 'https://static.rust-lang.org/dist/channel-rust-stable.toml' -OutFile $manifest -UseBasicParsing
        $inRustc = $false
        foreach ($line in [IO.File]::ReadLines($manifest)) {
            if ($line -match '^\[pkg\.rustc\]') { $inRustc = $true; continue }
            if ($inRustc -and $line -match '^version = "([0-9]+\.[0-9]+\.[0-9]+)') { return $Matches[1] }
        }
    }
    catch { }
    finally {
        Remove-Item $manifest -Force -ErrorAction SilentlyContinue
    }
    return $null
}

function Install-Rust {
    Write-Step 'Rust (rustup, cargo, rustfmt, clippy)'
    Update-SessionPath
    $fresh = $false
    if (-not (Test-Command rustup)) {
        if (Test-Command cargo) {
            Write-WarnLine "Rust est installé sans rustup ($((Get-Command cargo).Source)) : rustup sera ajouté"
        }
        $target = 'x86_64-pc-windows-msvc'
        if ($IsArm64) { $target = 'aarch64-pc-windows-msvc' }
        if ($DryRun) {
            Write-Info "[dry-run] rustup-init.exe ($target) -y --profile minimal --default-toolchain none"
        }
        else {
            $init = Join-Path ([IO.Path]::GetTempPath()) 'rustup-init.exe'
            Invoke-WebRequest -Uri "https://static.rust-lang.org/rustup/dist/$target/rustup-init.exe" -OutFile $init -UseBasicParsing
            # Aucune toolchain ici : celle du dépôt (rust-toolchain.toml) est installée juste après.
            & $init -y --profile minimal --default-toolchain none | Out-Host
            $code = $LASTEXITCODE
            Remove-Item $init -Force -ErrorAction SilentlyContinue
            if ($code -ne 0) { throw "rustup-init a échoué (code $code)" }
            Update-SessionPath
        }
        $fresh = $true
    }
    if ($DryRun) {
        Write-Info '[dry-run] installation de la toolchain de rust\rust-toolchain.toml'
        return
    }
    if (-not (Test-Command rustup)) { throw "rustup introuvable après installation (attendu dans $env:USERPROFILE\.cargo\bin)" }

    $file = Join-Path $Root 'rust\rust-toolchain.toml'
    $content = Read-Text $file
    $channel = ([regex]::Match($content, '(?m)^channel = "([^"]+)"')).Groups[1].Value
    if (-not $NoPin -and $channel -eq 'stable') {
        $version = Get-RustStableVersion
        if ($version -match '^\d+\.\d+\.\d+$') {
            Write-Text $file ($content -replace '(?m)^channel = "stable"', "channel = `"$version`"")
            Write-Info "rust-toolchain.toml : version fixée à $version"
            $channel = $version
        }
        else {
            Write-WarnLine 'version stable de Rust introuvable : rust-toolchain.toml reste sur « stable »'
        }
    }
    $rustDir = Join-Path $Root 'rust'
    $rustupWords = @(([string](Invoke-Quiet rustup @('--version'))) -split ' ')
    $rustupVersion = [version]'0.0.0'
    if ($rustupWords.Count -ge 2) { $rustupVersion = ConvertTo-Version $rustupWords[1] }
    if ($rustupVersion -ge [version]'1.28.0') {
        Invoke-Native -FilePath 'rustup' -ArgumentList @('toolchain', 'install') -WorkingDirectory $rustDir | Out-Null
    }
    else {
        Invoke-Native -FilePath 'rustup' -ArgumentList @('show') -WorkingDirectory $rustDir | Out-Null
    }
    if ($fresh) { Invoke-Native -FilePath 'rustup' -ArgumentList @('default', $channel) | Out-Null }
    Write-Ok "$(Invoke-Quiet rustc @('--version') $rustDir) / $(Invoke-Quiet cargo @('--version') $rustDir)"
}

# ----------------------------------------------------------------------------- GPU

function Find-NvidiaSmi {
    $cmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        (Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'),
        (Join-Path $env:ProgramFiles 'NVIDIA Corporation\NVSMI\nvidia-smi.exe')
    )
    foreach ($p in $candidates) { if (Test-Path $p) { return $p } }
    return $null
}

function Find-Gpu {
    Write-Step 'Détection du GPU'
    $smi = Find-NvidiaSmi
    if (-not $smi) {
        Write-Info 'aucun nvidia-smi : pas de GPU NVIDIA utilisable (ou pilote absent)'
        return
    }
    $line = Invoke-Quiet $smi @('--query-gpu=name,driver_version,compute_cap', '--format=csv,noheader')
    if (-not $line) {
        # Pilotes anciens : compute_cap n'existe pas dans --query-gpu
        $line = Invoke-Quiet $smi @('--query-gpu=name,driver_version', '--format=csv,noheader')
    }
    if (-not $line) {
        Write-WarnLine 'nvidia-smi est présent mais ne répond pas (pilote non chargé ?) : profil CPU'
        return
    }
    $fields = @((($line -split "`r?`n")[0] -split ',') | ForEach-Object { $_.Trim() })
    if ($fields.Count -lt 2) {
        Write-WarnLine "réponse inattendue de nvidia-smi ($line) : profil CPU"
        return
    }
    $cc = ''
    if ($fields.Count -ge 3 -and $fields[2] -match '^\d+\.\d+$') { $cc = $fields[2] }
    $cuda = ''
    $header = Invoke-Quiet $smi @()
    if ($header -and $header -match 'CUDA Version:\s*([0-9]+\.[0-9]+)') { $cuda = $Matches[1] }
    $script:Gpu = @{ Name = $fields[0]; Driver = $fields[1]; ComputeCap = $cc; Cuda = $cuda }
    $ccText = $cc
    if (-not $ccText) { $ccText = '?' }
    $cudaText = $cuda
    if (-not $cudaText) { $cudaText = '?' }
    Write-Ok "$($fields[0]) — pilote $($fields[1]), CUDA max $cudaText, compute capability $ccText"
}

# Mêmes règles que cuda_variant_for dans bootstrap.sh (PyTorch, décembre 2026).
function Get-CudaVariant([string]$Cuda, [string]$ComputeCap) {
    $turing = $true
    $legacy = $true
    if ($ComputeCap) {
        $cc = [version]$ComputeCap
        if ($cc -lt [version]'7.5') { $turing = $false }
        if ($cc -lt [version]'5.0' -or $cc -ge [version]'10.0') { $legacy = $false }
    }
    if (-not $Cuda) { return @('cpu', 'version CUDA du pilote illisible dans nvidia-smi') }
    $v = [version]$Cuda
    if ($turing -and $v -ge [version]'13.2') { return @('cu132', "pilote CUDA $Cuda >= 13.2") }
    if ($turing -and $v -ge [version]'13.0') {
        return @('cu130', "pilote CUDA $Cuda (13.0 ou 13.1) : PyTorch 2.14 ; mets le pilote à jour (R595+) pour la dernière version")
    }
    if ($legacy -and $v -ge [version]'12.6') {
        $sm = ''
        if ($ComputeCap) { $sm = ", GPU sm_$($ComputeCap.Replace('.', ''))" }
        return @('cu126', "pilote CUDA $Cuda$sm : build CUDA 12.6 (PyTorch 2.14)")
    }
    if ($ComputeCap -and ([version]$ComputeCap) -lt [version]'5.0') {
        return @('cpu', "GPU trop ancien (compute capability $ComputeCap < 5.0) pour les builds PyTorch actuels")
    }
    if ($turing) {
        return @('cpu', "pilote trop ancien (CUDA $Cuda) pour ce GPU : installe un pilote R580 ou plus récent (CUDA 13) puis relance")
    }
    return @('cpu', "pilote trop ancien (CUDA $Cuda) : installe un pilote >= R560 (CUDA 12.6) ; la branche R580 est la dernière à prendre en charge ce GPU")
}

function Select-TorchVariant {
    Write-Step 'Variante de PyTorch'
    if ($Device -eq 'cuda' -and $TorchVariant -eq 'cpu') { throw '-Device cuda et -TorchVariant cpu sont contradictoires' }
    if ($Device -eq 'cpu' -and $TorchVariant -and $TorchVariant -ne 'cpu') { throw "-Device cpu et -TorchVariant $TorchVariant sont contradictoires" }
    if ($TorchVariant) {
        $script:TorchExtra = $TorchVariant
        $script:VariantReason = 'imposée par -TorchVariant'
    }
    elseif ($Device -eq 'cpu') {
        $script:TorchExtra = 'cpu'
        $script:VariantReason = 'imposée par -Device cpu'
    }
    elseif ($null -eq $script:Gpu) {
        if ($Device -eq 'cuda') { throw '-Device cuda : aucun GPU NVIDIA détecté (nvidia-smi absent ou en échec)' }
        $script:TorchExtra = 'cpu'
        $script:VariantReason = 'aucun GPU NVIDIA détecté'
    }
    else {
        $decision = Get-CudaVariant $script:Gpu.Cuda $script:Gpu.ComputeCap
        $script:TorchExtra = $decision[0]
        $script:VariantReason = $decision[1]
        if ($script:TorchExtra -eq 'cpu' -and $Device -eq 'cuda') { throw "-Device cuda impossible : $($script:VariantReason)" }
    }
    if ($script:TorchExtra -eq 'cpu') { $script:DeviceSetting = 'cpu' }
    elseif ($Device -eq 'cuda') { $script:DeviceSetting = 'cuda' }
    else { $script:DeviceSetting = 'auto' }
    Write-Ok "extra « $($script:TorchExtra) » — $($script:VariantReason)"
    if ($script:TorchExtra -eq 'cpu' -and $null -ne $script:Gpu -and $Device -eq 'auto' -and -not $TorchVariant) {
        Write-WarnLine "GPU détecté mais non utilisable avec PyTorch : $($script:VariantReason)"
    }
    $needGb = 6
    if ($script:TorchExtra -ne 'cpu') { $needGb = 14 }
    try {
        $drive = Get-PSDrive -Name ($Root.Substring(0, 1)) -ErrorAction Stop
        $freeGb = [math]::Floor($drive.Free / 1GB)
        if ($freeGb -lt $needGb) {
            Write-WarnLine "espace libre faible : $freeGb Go disponibles, environ $needGb Go conseillés pour la variante $($script:TorchExtra)"
        }
    }
    catch { }
}

# ----------------------------------------------------------------------------- Python

function Set-EnvValue([string]$Key, [string]$Value) {
    $file = Join-Path $Root '.env'
    if ($DryRun) {
        Write-Info "[dry-run] .env : $Key=$Value"
        return
    }
    if (-not (Test-Path $file)) { Copy-Item (Join-Path $Root '.env.example') $file }
    $text = Read-Text $file
    $pattern = "(?m)^$([regex]::Escape($Key))=[^\r\n]*"
    if ([regex]::IsMatch($text, $pattern)) {
        $text = [regex]::Replace($text, $pattern, "$Key=$Value")
    }
    else {
        if ($text -and -not $text.EndsWith("`n")) { $text += "`r`n" }
        $text += "$Key=$Value`r`n"
    }
    Write-Text $file $text
}

function Test-PythonEnv([string]$CheckDevice) {
    $code = Invoke-Native -FilePath 'uv' -ArgumentList @('run', '--no-sync', 'python', '-m', 'ml_lab', 'check', '--device', $CheckDevice) -WorkingDirectory (Join-Path $Root 'python') -AllowFailure
    return ($code -eq 0)
}

function Sync-Python {
    Write-Step "Environnement Python (uv sync --extra $($script:TorchExtra))"
    $pyDir = Join-Path $Root 'python'
    if ($DryRun) {
        Write-Info "[dry-run] cd python ; uv python install ; uv sync --extra $($script:TorchExtra)"
        Set-EnvValue 'ML_LAB_DEVICE' $script:DeviceSetting
        Set-EnvValue 'ML_LAB_TORCH_EXTRA' $script:TorchExtra
        return
    }
    Invoke-Native -FilePath 'uv' -ArgumentList @('python', 'install') -WorkingDirectory $pyDir | Out-Null
    $autoFallback = ($Device -eq 'auto' -and -not $TorchVariant)
    $code = Invoke-Native -FilePath 'uv' -ArgumentList @('sync', '--extra', $script:TorchExtra) -WorkingDirectory $pyDir -AllowFailure
    if ($code -ne 0) {
        if ($script:TorchExtra -ne 'cpu' -and $autoFallback) {
            Write-WarnLine "échec de l'installation de PyTorch $($script:TorchExtra) : repli sur le CPU"
            $script:TorchExtra = 'cpu'
            $script:DeviceSetting = 'cpu'
            Invoke-Native -FilePath 'uv' -ArgumentList @('sync', '--extra', 'cpu') -WorkingDirectory $pyDir | Out-Null
        }
        else {
            throw "uv sync --extra $($script:TorchExtra) a échoué (voir le journal)"
        }
    }
    Set-EnvValue 'ML_LAB_DEVICE' $script:DeviceSetting
    Set-EnvValue 'ML_LAB_TORCH_EXTRA' $script:TorchExtra

    $checkDevice = 'cpu'
    if ($script:TorchExtra -ne 'cpu') { $checkDevice = 'cuda' }
    if (Test-PythonEnv $checkDevice) {
        Write-Ok "PyTorch fonctionne sur $checkDevice"
        return
    }
    if ($checkDevice -eq 'cuda' -and $autoFallback) {
        Write-WarnLine "PyTorch $($script:TorchExtra) installé mais CUDA inutilisable : repli sur le CPU"
        $script:TorchExtra = 'cpu'
        $script:DeviceSetting = 'cpu'
        Invoke-Native -FilePath 'uv' -ArgumentList @('sync', '--extra', 'cpu') -WorkingDirectory $pyDir | Out-Null
        Set-EnvValue 'ML_LAB_DEVICE' 'cpu'
        Set-EnvValue 'ML_LAB_TORCH_EXTRA' 'cpu'
        if (-not (Test-PythonEnv 'cpu')) { throw 'la vérification Python échoue aussi sur CPU' }
        Write-Ok 'PyTorch fonctionne sur cpu'
        return
    }
    throw "la vérification de l'environnement Python a échoué (voir ci-dessus)"
}

# ----------------------------------------------------------------------------- builds

function Build-Go {
    Write-Step 'CLI Go (go vet + build)'
    $goDir = Join-Path $Root 'go'
    if ($DryRun) {
        Write-Info '[dry-run] cd go ; go vet ./... ; go build -o bin\lab-predict.exe ./cmd/lab-predict'
        return
    }
    $version = Invoke-Quiet go @('env', 'GOVERSION') $goDir
    if (-not $NoPin -and -not ((Read-Text (Join-Path $goDir 'go.mod')) -match '(?m)^toolchain ')) {
        Invoke-Native -FilePath 'go' -ArgumentList @('mod', 'edit', "-toolchain=$version") -WorkingDirectory $goDir | Out-Null
        Write-Info "go.mod : toolchain fixée à $version"
    }
    Invoke-Native -FilePath 'go' -ArgumentList @('vet', './...') -WorkingDirectory $goDir | Out-Null
    Invoke-Native -FilePath 'go' -ArgumentList @('build', '-o', 'bin\lab-predict.exe', './cmd/lab-predict') -WorkingDirectory $goDir | Out-Null
    Write-Ok "go\bin\lab-predict.exe compilé ($version)"
}

function Build-Rust {
    Write-Step 'CLI Rust (cargo build --release)'
    $rustDir = Join-Path $Root 'rust'
    if ($DryRun) {
        Write-Info '[dry-run] cd rust ; cargo build --release'
        return
    }
    Invoke-Native -FilePath 'cargo' -ArgumentList @('build', '--release', '--quiet') -WorkingDirectory $rustDir | Out-Null
    Write-Ok "rust\target\release\lab-predict.exe compilé ($(Invoke-Quiet rustc @('--version') $rustDir))"
}

# ----------------------------------------------------------------------------- diagnostic

function Invoke-Doctor {
    Write-Step 'Diagnostic final (tests + parité Python/Go/Rust)'
    $skip = @()
    if ($SkipPython) { $skip += 'python' }
    if ($SkipGo) { $skip += 'go' }
    if ($SkipRust) { $skip += 'rust' }
    # PS 5.1 supprime les arguments vides passés aux exécutables : --skip seulement s'il a une valeur.
    $doctorArgs = @('..\scripts\doctor.py')
    if ($skip.Count -gt 0) { $doctorArgs += @('--skip', ($skip -join ',')) }
    if (-not (Test-Command uv)) {
        Write-WarnLine 'uv absent : diagnostic ignoré (relance sans -SkipPython)'
        return
    }
    if ($SkipPython) {
        $code = Invoke-Native -FilePath 'uv' -ArgumentList (@('run', '--no-project', 'python') + $doctorArgs) -WorkingDirectory (Join-Path $Root 'python') -AllowFailure
    }
    else {
        $code = Invoke-Native -FilePath 'uv' -ArgumentList (@('run', '--no-sync', 'python') + $doctorArgs) -WorkingDirectory (Join-Path $Root 'python') -AllowFailure
    }
    if ($code -ne 0) { Write-WarnLine 'le diagnostic signale au moins un échec (voir ci-dessus)' }
}

function Show-Summary {
    Write-Step 'Terminé'
    Write-Info "Variante PyTorch : $($script:TorchExtra) ($($script:VariantReason))"
    Write-Info "Appareil par défaut (.env) : ML_LAB_DEVICE=$($script:DeviceSetting)"
    Write-Info "Journal : $($script:LogFile)"
    if ($script:Warnings.Count -gt 0) {
        Write-Host ''
        Write-Host '    Avertissements :' -ForegroundColor Yellow
        foreach ($w in $script:Warnings) { Write-Host "      - $w" }
    }
    Write-Host ''
    Write-Host '    Pour la suite (nouveau terminal conseillé pour que le PATH soit à jour) :'
    Write-Host '      cd python ; uv run jupyter lab                         # notebooks'
    Write-Host '      cd python ; uv run pytest -q                           # tests Python'
    Write-Host '      cd python ; uv run python ..\scripts\parity.py         # parité Python/Go/Rust'
    Write-Host '      cd python ; uv run python ..\scripts\doctor.py         # diagnostic complet'
}

# ----------------------------------------------------------------------------- main

$exitCode = 0
$transcript = $false
try {
    $logDir = Join-Path $Root '.bootstrap'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $script:LogFile = Join-Path $logDir ('bootstrap-' + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ') + '.log')
    Start-Transcript -Path $script:LogFile -Append | Out-Null
    $transcript = $true

    $title = 'Laboratoire ML/DL — installation'
    if ($DryRun) { $title += ' (simulation)' }
    Write-Step $title
    Show-System
    Install-Git
    if (-not $SkipPython) { Install-Uv }
    if (-not $SkipGo) { Install-Go }
    if (-not $SkipRust) {
        Install-BuildTools
        Install-Rust
    }
    if ($WithVSCode) { Install-VSCode }
    if (-not $SkipPython) {
        Find-Gpu
        Select-TorchVariant
        Sync-Python
    }
    else {
        $script:VariantReason = 'environnement Python non installé (-SkipPython)'
    }
    if (-not $SkipGo) { Build-Go }
    if (-not $SkipRust) { Build-Rust }
    if (-not $SkipChecks) { Invoke-Doctor }
    Show-Summary
}
catch {
    Write-Host ''
    Write-Host "[KO] $($_.Exception.Message)" -ForegroundColor Red
    if ($script:LogFile) { Write-Host "     Journal complet : $($script:LogFile)" }
    $exitCode = 1
}
finally {
    if ($transcript) { Stop-Transcript | Out-Null }
}
exit $exitCode
