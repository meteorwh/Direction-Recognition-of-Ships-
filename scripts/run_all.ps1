# =============================================================================
#  HRSC-2016 bow-stern recognition - full reproduction (Windows / PowerShell)
# -----------------------------------------------------------------------------
#  Usage:
#      .\scripts\run_all.ps1
#      $env:SKIP_TRAIN="1"; .\scripts\run_all.ps1
#
#  Every stage reads configs\default.yaml; nothing is hard-coded here except the
#  (backbone, seed) loop, which mirrors the paper's 4 x 3 design.
# =============================================================================
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Python = if ($env:PYTHON) { $env:PYTHON } else { "python" }
$Config = if ($env:CONFIG) { $env:CONFIG } else { "configs/default.yaml" }
$Backbones = if ($env:BACKBONES) { $env:BACKBONES -split '\s+' } else { @("n", "s", "m", "l") }
$Seeds = if ($env:SEEDS) { $env:SEEDS -split '\s+' } else { @("0", "1", "2") }
$SkipPrepare = $env:SKIP_PREPARE -eq "1"
$SkipTrain = $env:SKIP_TRAIN -eq "1"

Write-Host "== 0. environment =="
& $Python -c @"
import sys
print('python', sys.version.split()[0])
for name in ('torch', 'cv2', 'sklearn', 'numpy'):
    try:
        module = __import__(name)
        print(name, getattr(module, '__version__', '?'))
    except Exception as exc:
        print(name, 'MISSING:', exc)
"@

if (-not $SkipPrepare) {
    Write-Host "== 1. prepare HRSC-2016 (YOLO labels + bow GT) =="
    & $Python data/prepare_hrsc.py --config $Config --run-id main
}

if (-not $SkipTrain) {
    Write-Host "== 2. train YOLOv5 n/s/m/l x seeds 0/1/2 =="
    & $Python detect/train_yolo.py --config $Config --run-id main --backbones @Backbones --seeds @Seeds
}

Write-Host "== 3. detect + geometry + evaluate =="
foreach ($backbone in $Backbones) {
    foreach ($seed in $Seeds) {
        $name = "${backbone}_seed${seed}"
        $weights = "runs/train/main/yolo/$name/weights/best.pt"
        if (-not (Test-Path $weights)) {
            Write-Host "skip $name: no checkpoint at $weights"
            continue
        }
        & $Python detect/infer_yolo.py --config $Config --run-id $name --weights $weights --split test
        & $Python eval/evaluate.py --config $Config --run-id $name --detections "runs/detect/$name/detections_test.json" --split test
    }
}

Write-Host "== 4. Table 3 (ablation), Table 4 (backbones), sensitivity, figures =="
& $Python eval/ablation.py --config $Config --run-id main --result runs/evaluate/s_seed0/result_test.json --weights runs/train/main/yolo/s_seed0/weights/best.pt
& $Python eval/backbone_study.py --config $Config --run-id main --root runs/evaluate
& $Python eval/sensitivity.py --config $Config --run-id main --detections runs/detect/s_seed0/detections_test.json --split test
& $Python eval/visualize.py --config $Config --run-id main --predictions runs/evaluate/s_seed0/predictions_test.json

Write-Host "== done: see runs/ =="
