# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-directory specification for Decode Vision Local AI Engine."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

block_cipher = None

BACKEND_DIR = Path(SPECPATH).resolve()
REPO_ROOT = BACKEND_DIR.parent

datas = []
binaries = []
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "sqlalchemy.sql.default_comparator",
    "sklearn.utils._cython_blas",
    "sklearn.neighbors._typedefs",
    "sklearn.neighbors._quad_tree",
    "sklearn.tree._utils",
    "pypdfium2",
    "docx",
    "reportlab",
]

for pkg in ("rapidocr_onnxruntime", "onnxruntime", "transformers", "timm", "skimage", "pypdfium2"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

# Bundle models & manifests if present
models_dir = REPO_ROOT / "models"
for sub in ("manifests", "configurations", "weights", "pretrained"):
    src = models_dir / sub
    if src.exists():
        datas.append((str(src), f"models/{sub}"))

a = Analysis(
    [str(BACKEND_DIR / "run_server.py")],
    pathex=[str(BACKEND_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib.tests", "IPython", "jupyter"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DecodeVisionEngine",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(REPO_ROOT / "installer" / "assets" / "decode_vision.ico")
    if (REPO_ROOT / "installer" / "assets" / "decode_vision.ico").exists()
    else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="DecodeVisionEngine",
)
