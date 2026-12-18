# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files

SRC = 'E:\\클로드 작업\\Monochrome\\patch 제작자료\\번역'

datas = [
    (SRC + '\\english_source_manifest_3.1.json', '.'),
    (SRC + '\\title_lang_3.0_clean.patch', '.'),
    (SRC + '\\fonts_2.0.patch', '.'),
]
datas += collect_data_files('UnityPy')


a = Analysis(
    [SRC + '\\monochrome_japanese_patcher.py'],
    pathex=[SRC],
    binaries=[],
    datas=datas,
    hiddenimports=['UnityPy.resources'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'tensorflow', 'torchvision', 'pandas', 'matplotlib', 'scipy', 'sklearn', 'cv2', 'pygame', 'pyfmodex', 'fmod_toolkit'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='MonochromeMobius_KR_Patch_3.2',
    icon='E:\\클로드 작업\\Monochrome\\ico.ico',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir='.',
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
