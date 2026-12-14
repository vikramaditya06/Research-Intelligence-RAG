$ErrorActionPreference = "Stop"
$env:GIT_PAGER = "cat"

$SourceRoot = $PSScriptRoot
$RepoRoot = "$env:USERPROFILE\Downloads\Research_Intelligence_RAG_github_sync"

Write-Host "=== Verify source package and existing GitHub clone ===" -ForegroundColor Cyan
if (!(Test-Path (Join-Path $SourceRoot "render.yaml"))) { throw "render.yaml is missing from the deployment package." }
if (!(Test-Path (Join-Path $SourceRoot "web\package.json"))) { throw "Next.js frontend is missing from the deployment package." }
if (!(Test-Path (Join-Path $RepoRoot ".git"))) { throw "GitHub clone not found at $RepoRoot. Clone the repository first." }

$remote = (git -C $RepoRoot remote get-url origin).Trim()
if ($remote -notmatch "vikramaditya06/Research-Intelligence-RAG") { throw "Unexpected Git remote: $remote" }

$branch = (git -C $RepoRoot branch --show-current).Trim()
if ($branch -ne "main") { throw "Expected main branch, found $branch." }

$dirty = git -C $RepoRoot status --porcelain
if ($dirty) { throw "GitHub clone has uncommitted changes. Inspect it before continuing." }

Write-Host "Fetching latest main branch..." -ForegroundColor Cyan
git -C $RepoRoot fetch origin
if ($LASTEXITCODE -ne 0) { throw "git fetch failed." }
git -C $RepoRoot pull --ff-only origin main
if ($LASTEXITCODE -ne 0) { throw "git pull failed; local main could not fast-forward." }

Write-Host "=== Copy deployment-ready project files ===" -ForegroundColor Cyan
$copyArgs = @(
    $SourceRoot, $RepoRoot,
    "/E", "/COPY:DAT", "/DCOPY:DAT", "/R:2", "/W:1", "/NFL", "/NDL", "/NP",
    "/XD",
    (Join-Path $SourceRoot ".git"),
    (Join-Path $SourceRoot ".venv"),
    (Join-Path $SourceRoot ".pytest_cache"),
    (Join-Path $SourceRoot "__pycache__"),
    (Join-Path $SourceRoot "data\documents"),
    (Join-Path $SourceRoot "web\node_modules"),
    (Join-Path $SourceRoot "web\.next"),
    (Join-Path $SourceRoot "web\.vercel"),
    "/XF",
    ".env", "*.pem", "*.key", "*.p12", "*.pfx", "*.sqlite", "*.sqlite3", "*.db", "*.log", "*.pyc"
)
& robocopy @copyArgs
$copyCode = $LASTEXITCODE
if ($copyCode -ge 8) { throw "Robocopy failed with code $copyCode." }

Write-Host "=== Check secret exclusion ===" -ForegroundColor Cyan
if (Test-Path (Join-Path $RepoRoot ".env")) { throw "A .env file exists in the GitHub clone; remove it from the clone before continuing." }
git -C $RepoRoot check-ignore -q .env
if ($LASTEXITCODE -ne 0) { throw ".env is not ignored by .gitignore." }

# Add only the project changes. Existing Git history is preserved.
git -C $RepoRoot add -A
if ($LASTEXITCODE -ne 0) { throw "git add failed." }

$staged = @(git -C $RepoRoot diff --cached --name-only)
if ($staged.Count -eq 0) { throw "No changes were staged; nothing to publish." }

$unsafe = @($staged | Where-Object {
    $_ -match '(?i)(^|/)\.env($|/)|(^|/)\.env\.(?!example$)|\.(pem|key|p12|pfx|sqlite|sqlite3|db|log)$|\.pyc$|(^|/)data/documents/(?!\.gitkeep$)'
})
if ($unsafe.Count -gt 0) {
    Write-Host "Blocked files:" -ForegroundColor Red
    $unsafe | ForEach-Object { Write-Host $_ -ForegroundColor Red }
    throw "Potential secret, local database, or uploaded file staged. Commit stopped."
}

$diff = (git -C $RepoRoot diff --cached --no-ext-diff) -join "`n"
if ($diff -match '(?i)AIza[A-Za-z0-9_-]{30,}|sk-[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----') {
    throw "Possible API key or private key found in staged content. Commit stopped."
}

Write-Host "Staged file summary:" -ForegroundColor Cyan
git -C $RepoRoot diff --cached --stat
Write-Host "Staged files: $($staged.Count)" -ForegroundColor Green

$identity = (git -C $RepoRoot config user.name 2>$null)
if (!$identity) {
    $identity = Read-Host "Git commit name"
    git -C $RepoRoot config user.name "$identity"
}
$email = (git -C $RepoRoot config user.email 2>$null)
if (!$email) {
    $email = Read-Host "Git commit email"
    git -C $RepoRoot config user.email "$email"
}

Write-Host "=== Commit deployment files ===" -ForegroundColor Cyan
git -C $RepoRoot commit -m "Prepare Vercel and Render deployment"
if ($LASTEXITCODE -ne 0) { throw "git commit failed." }

Write-Host "=== Push to existing GitHub main branch ===" -ForegroundColor Cyan
git -C $RepoRoot push origin main
if ($LASTEXITCODE -ne 0) { throw "git push failed. Review the GitHub authentication or branch error." }

Write-Host "=== Published successfully ===" -ForegroundColor Green
git -C $RepoRoot status --short --branch
git -C $RepoRoot log -1 --oneline
Write-Host "Repository: https://github.com/vikramaditya06/Research-Intelligence-RAG" -ForegroundColor Green
