$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$venvPath = Join-Path $projectRoot ".venv"

Set-Location $projectRoot

if (-not (Test-Path $venvPath)) {
    py -3 -m venv .venv
}

& "$venvPath\Scripts\python.exe" -m pip install --upgrade pip
& "$venvPath\Scripts\python.exe" -m pip install -r "$projectRoot\requirements.txt"

Write-Host "`n[1/4] Prompt template demo"
& "$venvPath\Scripts\python.exe" "$projectRoot\src\prompt_templates.py"

Write-Host "`n[2/4] RAG retrieval demo"
& "$venvPath\Scripts\python.exe" "$projectRoot\src\rag_pipeline.py" `
  --query "What are common sepsis red flags in adults?" `
  --specialty emergency `
  --evidence summary `
  --answer-mode retrieve

Write-Host "`n[3/4] Fine-tuning approach report"
& "$venvPath\Scripts\python.exe" "$projectRoot\src\fine_tuning_approach.py"

Write-Host "`n[4/4] Full assessment demo (non-interactive)"
"2" | & "$venvPath\Scripts\python.exe" "$projectRoot\src\main.py"

Write-Host "`nProject run completed."
