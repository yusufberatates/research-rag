<#
  Open the research_rag web interface at http://127.0.0.1:8501 (this computer only).

       .\run_ui.ps1                    # $env:OLLAMA_LLM_MODEL, else research-small if installed, else research
       .\run_ui.ps1 -Model phi4-mini   # any model shown by 'ollama list'

  Make sure Ollama is running first ('ollama serve' or the Ollama app).
  The UI owns the vector store while open: close it before running other
  research_rag commands such as run_tier1_pilot.ps1.
#>
param(
    [int]$Port = 8501,
    [string]$Model = $env:OLLAMA_LLM_MODEL
)

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
if (-not $Model) {
    # The small model if you have it, else the default from config.py.
    $Model = if ((ollama list) -match "^research-small[:\s]") { "research-small" } else { "research" }
}
$env:OLLAMA_LLM_MODEL = $Model
Set-Location $PSScriptRoot
Write-Host "LLM model: $Model"
python main.py ui --port $Port
