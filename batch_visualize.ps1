# Batch visualize causal graphs
param([string]$InputDir = "output/batch_robot", [string]$OutputDir = "output/visualizations")

$taskFiles = Get-ChildItem -Path $InputDir -Filter "*.json"
if ($taskFiles.Count -eq 0) { Write-Host "[WARN] No JSON files found in $InputDir"; exit 1 }

Write-Host "[INFO] Found $($taskFiles.Count) tasks, generating visualizations..."

foreach ($file in $taskFiles) {
    $baseName = $file.BaseName
    $dotPath = Join-Path $OutputDir "$baseName.dot"
    $pngPath = Join-Path $OutputDir "$baseName.png"
    
    Write-Host "[PROCESSING] $baseName"
    python visualize_logic_graph.py --task_json $file.FullName --dot $dotPath --png $pngPath 2>$null
}

Write-Host "[DONE] Visualizations saved to: $OutputDir"
