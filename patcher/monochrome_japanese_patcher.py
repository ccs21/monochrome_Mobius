"""GUI for the English source-text patch with display-field protection."""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
import traceback
import uuid
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPushButton, QTextEdit, QVBoxLayout, QWidget,
)

from japanese_source_patch import apply_manifest, locate_windows, restore_from_report


GAME_EXE = "MonochromeMobius Rights and Wrongs Forgotten.exe"
MANIFEST = "english_source_manifest_3.1.json"
TITLE_BUNDLE = "title_lang_3.0_clean.patch"
FONT_BUNDLE = "fonts_2.0.patch"


def resource_dir() -> Path:
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


# All temporary files live next to the patcher (never in AppData/%TEMP%)
# and are removed when the patcher exits.
WORK_DIR = app_dir() / "_kor_patch_tmp"


def cleanup_work_dir() -> None:
    shutil.rmtree(WORK_DIR, ignore_errors=True)


def setup_work_dir() -> str | None:
    try:
        cleanup_work_dir()  # leftovers from an abnormal exit
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        probe = WORK_DIR / ".write_test"
        probe.write_bytes(b"")
        probe.unlink()
    except OSError as exc:
        return f"{app_dir()} 폴더에 쓸 수 없습니다 ({exc}). 패처를 바탕화면 등 쓰기 가능한 폴더로 옮겨 실행해 주세요."
    os.environ["TEMP"] = os.environ["TMP"] = str(WORK_DIR)
    tempfile.tempdir = str(WORK_DIR)
    atexit.register(cleanup_work_dir)
    return None


class PatchJob(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, mode: str, game_root: Path, manifest: Path | None = None,
                 report: Path | None = None):
        super().__init__()
        self.mode = mode
        self.game_root = game_root
        self.manifest = manifest
        self.report = report

    def run(self) -> None:
        try:
            if self.mode == "restore":
                assert self.report is not None
                result = restore_from_report(self.game_root, self.report)
            else:
                assert self.manifest is not None and self.report is not None
                result = apply_manifest(self.manifest, self.game_root,
                                        dry_run=self.mode == "scan", report_path=self.report,
                                        logo_bundle=resource_dir() / TITLE_BUNDLE,
                                        font_bundle=resource_dir() / FONT_BUNDLE)
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class PatcherWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("모노크롬 뫼비우스 한국어 패치 3.2 — 영어 원문 대조")
        self.resize(680, 400)
        self.game_root: Path | None = None
        self.manifest = resource_dir() / MANIFEST
        self.job: PatchJob | None = None
        self.preflight_ready = False

        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        browse = QPushButton("게임 선택")
        browse.clicked.connect(self.select_game)
        row = QHBoxLayout()
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.scan_button = QPushButton("파일 검사")
        self.scan_button.clicked.connect(self.scan)
        self.apply_button = QPushButton("패치 적용")
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self.apply)
        self.restore_button = QPushButton("백업 복원")
        self.restore_button.clicked.connect(self.restore)
        buttons = QHBoxLayout()
        buttons.addWidget(self.scan_button)
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.restore_button)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("게임 실행 파일을 선택한 뒤 영어 원문을 검사하세요."))
        layout.addLayout(row)
        layout.addWidget(self.log, 1)
        layout.addLayout(buttons)
        self.write("패치는 설치된 lang.en의 영어 원문과 번역 목록을 직접 대조합니다.")
        self.write("이전 버전(3.0·3.1)이 적용돼 있다면 먼저 '백업 복원'으로 원복한 뒤 3.2를 적용하세요.")
        if not self.manifest.is_file():
            self.write(f"[오류] 번역 목록이 없습니다: {self.manifest}")

    def write(self, message: str) -> None:
        self.log.append(message)

    def select_game(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "게임 실행 파일 선택", "", "실행 파일 (*.exe)")
        if not path:
            return
        exe = Path(path).resolve()
        if exe.name != GAME_EXE:
            QMessageBox.warning(self, "경로 오류", "모노크롬 뫼비우스 실행 파일을 선택해 주세요.")
            return
        try:
            locate_windows(exe.parent)
        except Exception as exc:
            QMessageBox.warning(self, "경로 오류", str(exc))
            return
        self.game_root = exe.parent
        self.path_edit.setText(str(exe))
        self.preflight_ready = False
        self.apply_button.setEnabled(False)
        self.write(f"선택: {exe.parent}")

    def launch(self, mode: str, report: Path) -> None:
        if self.game_root is None:
            QMessageBox.warning(self, "경로 오류", "게임을 먼저 선택해 주세요.")
            return
        self.scan_button.setEnabled(False)
        self.apply_button.setEnabled(False)
        self.restore_button.setEnabled(False)
        self.write({"scan": "원문 검사 중...", "apply": "백업 및 번역 적용 중...", "restore": "백업 복원 중..."}[mode])
        self.job = PatchJob(mode, self.game_root, self.manifest, report)
        self.job.finished_ok.connect(lambda result: self.finished(mode, result, report))
        self.job.failed.connect(self.failed)
        self.job.start()

    def scan(self) -> None:
        if not self.manifest.is_file():
            QMessageBox.warning(self, "번역 목록 오류", f"번역 목록이 없습니다: {self.manifest}")
            return
        report = WORK_DIR / f"monochrome_en_3.2_scan_{uuid.uuid4().hex}.json"
        self.launch("scan", report)

    def apply(self) -> None:
        if self.game_root is None or not self.preflight_ready:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = self.game_root / f"Monochrome_KR_EN_install_3.2_{stamp}_{uuid.uuid4().hex[:8]}.json"
        self.launch("apply", report)

    def restore(self) -> None:
        if self.game_root is None:
            QMessageBox.warning(self, "경로 오류", "게임을 먼저 선택해 주세요.")
            return
        report, _ = QFileDialog.getOpenFileName(self, "설치 보고서 선택", str(self.game_root), "JSON (*.json)")
        if report:
            self.launch("restore", Path(report))

    def finished(self, mode: str, result: dict, report: Path) -> None:
        self.scan_button.setEnabled(True)
        self.restore_button.setEnabled(True)
        if mode == "restore":
            self.preflight_ready = False
            self.write(f"복원 완료: {result['restored_files']}개 파일")
            QMessageBox.information(self, "복원 완료", f"{result['restored_files']}개 파일을 복원했습니다.")
            return
        self.write(f"검사 {result['scanned_files']}개 / 번역 대상 {result['changed_files']}개 파일, "
                   f"{result['changed_fields']}개 텍스트 / 충돌 {result['ambiguous_fields']}개")
        self.write(f"로고 {result['logo_changed']}개 / 폰트 {result['font_changed']}개")
        if result.get("generic_unmatched"):
            self.write(f"문맥 없이 구분 불가한 짧은 영어 항목 {result['generic_unmatched']}개는 건너뜀")
        if mode == "scan":
            self.preflight_ready = result["changed_files"] > 0
            self.apply_button.setEnabled(self.preflight_ready)
            self.write("상세 검사 보고서(패처 종료 시 삭제): " + str(report))
        else:
            self.preflight_ready = False
            self.write(f"설치 보고서 및 복원 정보: {report}")
            QMessageBox.information(self, "패치 완료", "한국어 번역을 적용했습니다. 게임을 실행해 확인해 주세요.")

    def failed(self, message: str) -> None:
        self.scan_button.setEnabled(True)
        self.restore_button.setEnabled(True)
        self.preflight_ready = False
        self.write("[오류] " + message)
        QMessageBox.critical(self, "패치 오류", message)


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] == "--scan-game" and sys.argv[3] == "--report":
        try:
            apply_manifest(resource_dir() / MANIFEST, Path(sys.argv[2]),
                           dry_run=True, report_path=Path(sys.argv[4]),
                           logo_bundle=resource_dir() / TITLE_BUNDLE,
                           font_bundle=resource_dir() / FONT_BUNDLE)
        except Exception:
            Path(sys.argv[4] + ".error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        return
    app = QApplication(sys.argv)
    error = setup_work_dir()
    if error:
        QMessageBox.critical(None, "폴더 오류", error)
        sys.exit(1)
    window = PatcherWindow()
    window.show()
    code = app.exec()
    cleanup_work_dir()
    sys.exit(code)


if __name__ == "__main__":
    main()
