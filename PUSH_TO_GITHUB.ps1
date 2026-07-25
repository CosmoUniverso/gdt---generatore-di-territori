$ErrorActionPreference = "Stop"

$Repo = "https://github.com/CosmoUniverso/gdt---generatore-di-territori.git"

Write-Host "Controllo file potenzialmente sensibili..."
$blocked = Get-ChildItem -Recurse -File | Where-Object {
    $_.Extension -in ".xlsx", ".xls", ".sqlite", ".sqlite3", ".db", ".graphml", ".npz", ".parquet", ".geojson", ".png", ".jpg", ".jpeg", ".zip"
}
if ($blocked) {
    $blocked | ForEach-Object { Write-Host "BLOCCATO: $($_.FullName)" }
    throw "Rimuovi i file elencati prima del push."
}

git init
git branch -M main
git add .
git status --short

git commit -m "feat: publish sanitized GDT source and documentation"

if (git remote | Select-String -SimpleMatch "origin") {
    git remote set-url origin $Repo
} else {
    git remote add origin $Repo
}

git push -u origin main
