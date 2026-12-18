$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "Python venv not found at $Py" }

Write-Host "Downloading licensed pretrained models (ResNet-18, TrOCR)..." -ForegroundColor Cyan
& $Py -c @"
import sys
from pathlib import Path
sys.path.insert(0, r'$Root\scripts')
import prepare_and_train_models as p
from app.core.device import get_device_manager
dev = get_device_manager('auto').get_torch_device()
mdir = Path(r'$Root\models')
u = {}
u['resnet18-imagenet1k'] = p.prepare_resnet18_backbone(mdir)
u['trocr-handwritten'] = p.prepare_trocr(mdir, dev)
p.update_manifest(mdir, u)
print('Pretrained models prepared.')
"@
