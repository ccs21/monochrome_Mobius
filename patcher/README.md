# 한글패치 패처 (3.x)

모노크롬 뫼비우스 한국어 패치 3.x 패처 소스입니다. 설치된 `lang.en`의 영어 원문을 번역 목록과 대조해 표시용 필드만 바꿉니다.

- `monochrome_japanese_patcher.py`: GUI (PySide6)
- `japanese_source_patch.py`: 검사, 적용, 복원 로직 (UnityPy)
- `display_field_policy.py`: 번역 허용 필드 정책
- `MonochromeMobius_KR_Patch_3.2.spec`: PyInstaller 단일 파일 빌드 설정

빌드에 필요한 데이터 파일(`english_source_manifest_3.1.json`, `title_lang_3.0_clean.patch`, `fonts_2.0.patch`)과 아이콘은 저장소에 포함하지 않습니다. spec의 경로를 자기 환경에 맞게 고친 뒤 빌드하세요.

```
pyinstaller --noconfirm --clean MonochromeMobius_KR_Patch_3.2.spec
```

빌드 환경: Python 3.10, PyInstaller 6.13

## 3.2 변경 사항

- 스팀 기본 설치 경로(`C:\Program Files (x86)\Steam\...`)에서 `excel_data\worldmappurposeiconactivation\lang.en`의 백업 경로가 Windows 경로 길이 제한(260자)을 넘어 패치가 실패하던 문제를 고쳤습니다. 이제 확장 경로(`\\?\`)를 써서 경로 길이와 상관없이 백업, 적용, 복원이 됩니다.
- 파일 교체에 실패하면 실패한 파일과 원복 여부를 알려 줍니다.
- 임시 파일을 시스템 임시 폴더가 아니라 패처 옆 `_kor_patch_tmp`에 만들고, 종료할 때 지웁니다.
