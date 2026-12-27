# PyInstaller recipe for the desktop app. Run it through build-desktop.bat.
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                VarFileInfo, VarStruct, VSVersionInfo)

# The name that Task Manager and the file's properties show.
version = VSVersionInfo(
    ffi=FixedFileInfo(filevers=(1, 0, 0, 0), prodvers=(1, 0, 0, 0)),
    kids=[StringFileInfo([StringTable("040904B0", [
        StringStruct("FileDescription", "AnomalyNet"), StringStruct("ProductName", "AnomalyNet"),
        StringStruct("FileVersion", "1.0.0"), StringStruct("ProductVersion", "1.0.0"),
        StringStruct("OriginalFilename", "AnomalyNet.exe")])]),
        VarFileInfo([VarStruct("Translation", [1033, 1200])])])

a = Analysis(
    ["desktop.py"],
    datas=[("../frontend/dist", "frontend/dist"), ("desktop.ico", "."),
           *collect_data_files("kernels")],  # transformers cannot load BERT without these
    hiddenimports=["transformers.models.distilbert.modeling_distilbert",
                   "transformers.models.distilbert.configuration_distilbert",
                   "transformers.models.distilbert.tokenization_distilbert",
                   "transformers.models.bert.tokenization_bert"],
    excludes=["pytest", "tkinter", "matplotlib", "IPython"],
)
exe = EXE(PYZ(a.pure), a.scripts, exclude_binaries=True, name="AnomalyNet", icon="desktop.ico",
          version=version, console=False, upx=False)
COLLECT(exe, a.binaries, a.datas, name="AnomalyNet", upx=False)
