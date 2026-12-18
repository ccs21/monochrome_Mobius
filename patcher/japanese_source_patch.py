"""Build and apply source-text Korean patches to Japanese Unity lang bundles.

The manifest contains text pairs and optional location hints, never replacement
bundle bytes. UnityPy rebuilds each changed bundle from the installed file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import UnityPy
from display_field_policy import POLICY_VERSION, is_display_field

UnityPy.config.FALLBACK_UNITY_VERSION = "2020.3.29f1"


PATH_TOKEN = re.compile(r"^([^\[]+)((?:\[\d+\])*)$")
INDEX = re.compile(r"\[(\d+)\]")


def long_path(path: Path) -> Path:
    """Return a Windows extended-length path so deep game folders work.

    The default Steam folder already puts some bundles near MAX_PATH (260).
    e.g. excel_data/worldmappurposeiconactivation/lang.en is 234 chars, and its
    .kor-backup-<hash> name is 262 chars, so a plain rename fails with
    WinError 3 even though lang.en exists.
    """
    if os.name != "nt":
        return path
    text = str(path)
    if text.startswith("\\\\?\\"):
        return path
    text = os.path.abspath(text)
    if text.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + text[2:])
    return Path("\\\\?\\" + text)


def display_path(path: Path | str) -> str:
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[8:]
    return text[4:] if text.startswith("\\\\?\\") else text


def locate_windows(game_root: Path) -> Path:
    game_root = long_path(game_root)
    matches = list(game_root.glob("*_Data/StreamingAssets/Windows"))
    if len(matches) != 1:
        raise ValueError(f"Expected one *_Data/StreamingAssets/Windows under {display_path(game_root)}; found {len(matches)}")
    return matches[0]


def string_fields(node: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from string_fields(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from string_fields(value, f"{path}[{index}]")
    elif isinstance(node, str):
        yield path, node


def set_field(tree: Any, path: str, value: str) -> None:
    tokens = path.split(".")
    node = tree
    for token in tokens[:-1]:
        match = PATH_TOKEN.fullmatch(token)
        if match is None or not isinstance(node, dict):
            raise KeyError(path)
        node = node[match.group(1)]
        for index in INDEX.findall(match.group(2)):
            node = node[int(index)]
    match = PATH_TOKEN.fullmatch(tokens[-1])
    if match is None or not isinstance(node, dict):
        raise KeyError(path)
    key = match.group(1)
    indices = INDEX.findall(match.group(2))
    if indices:
        item = node[key]
        for index in indices[:-1]:
            item = item[int(index)]
        item[int(indices[-1])] = value
    else:
        node[key] = value


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def unescape_tsv_text(value: str) -> str:
    """Restore control characters escaped by the localization TSV extractor."""
    return value.replace("\\t", "\t").replace("\\r", "\r").replace("\\n", "\n")


def cosmetic_key(value: str) -> str:
    """Compare only formatting differences when deriving an old-build source alias."""
    value = value.replace("\\n", "\n").replace("\\r", "\r").replace("\\t", "\t")
    value = value.replace("ㆍ", "・").replace("ᆞ", "・")
    value = unicodedata.normalize("NFKC", value)
    return "".join(char for char in value if not char.isspace() and char not in '「」"')


def adapt_linebreaks(raw_target: str, old_source: str) -> str:
    """Keep the old bundle's literal-vs-real newline pattern when counts match."""
    old_breaks = re.findall(r"\\n|\r\n|\n", old_source)
    if not old_breaks or raw_target.count("\\n") != len(old_breaks):
        return raw_target
    iterator = iter(old_breaks)
    return re.sub(r"\\n", lambda _: next(iterator), raw_target)


def build_manifest(ui_tsv: Path, scenario_tsv: Path, old_game: Path, output: Path) -> dict[str, Any]:
    windows = locate_windows(old_game)
    entries: list[dict[str, Any]] = []
    ui_rows_by_dir: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ui_raw_by_hint: dict[tuple[str, int, str], tuple[str, str]] = {}
    ui_raw_variants = 0
    for row in read_tsv(ui_tsv):
        raw_source, raw_target = row["ja_text"], row["en_text"]
        source, target = unescape_tsv_text(raw_source), unescape_tsv_text(raw_target)
        if source and target and source != target and row.get("exclude_same_jp") != "1":
            entry = {
                "source": source, "target": target,
                "rel_dir": row["rel_dir"].replace("\\", "/"),
                "object_id": int(row["object_id"]),
                "field_path": row["field_path"],
                "kind": "ui",
            }
            entries.append(entry)
            ui_rows_by_dir[entry["rel_dir"]].append(entry)
            ui_raw_by_hint[(entry["rel_dir"], entry["object_id"], entry["field_path"])] = (raw_source, raw_target)
            if raw_source != source:
                entries.append(dict(entry, source=raw_source, target=raw_target, kind="ui_raw"))
                ui_raw_variants += 1

    ui_exact = 0
    ui_raw_exact = 0
    ui_old_aliases = 0
    ui_changed_source = 0
    ui_missing_hint = 0
    for rel_dir, rows in ui_rows_by_dir.items():
        path = windows / rel_dir / "lang.ja"
        if not path.exists():
            raise FileNotFoundError(path)
        env = UnityPy.load(str(path))
        fields_by_id = {}
        for obj in env.objects:
            if obj.type.name == "MonoBehaviour":
                fields_by_id[int(obj.path_id)] = dict(string_fields(obj.read_typetree()))
        for entry in rows:
            old_source = fields_by_id.get(entry["object_id"], {}).get(entry["field_path"])
            raw_source, raw_target = ui_raw_by_hint[(rel_dir, entry["object_id"], entry["field_path"])]
            if old_source is None:
                ui_missing_hint += 1
            elif old_source == entry["source"]:
                ui_exact += 1
            elif old_source == raw_source:
                ui_raw_exact += 1
            elif cosmetic_key(old_source) in (cosmetic_key(entry["source"]), cosmetic_key(raw_source)):
                target = adapt_linebreaks(raw_target, old_source) if "\\n" in old_source else entry["target"]
                alias = dict(entry, source=old_source, target=target, kind="ui_old_alias")
                entries.append(alias)
                ui_old_aliases += 1
            else:
                ui_changed_source += 1

    korean = {(row["asset"], row["label"]): row["text"] for row in read_tsv(scenario_tsv)}
    found_keys: set[tuple[str, str]] = set()
    mes_root = windows / "asset_bundle_variant" / "adv" / "mes"
    for bundle in sorted(mes_root.glob("scenarios_*/lang.ja")):
        asset = bundle.parent.name.removeprefix("scenarios_")
        rel_dir = bundle.parent.relative_to(windows).as_posix()
        env = UnityPy.load(str(bundle))
        for obj in env.objects:
            if obj.type.name != "MonoBehaviour":
                continue
            try:
                tree = obj.read_typetree()
            except Exception:
                continue
            def walk(node: Any, path: str = "") -> None:
                if isinstance(node, dict):
                    label = node.get("Label")
                    source = node.get("messageText")
                    if isinstance(label, str) and isinstance(source, str):
                        key = (asset, label)
                        target = korean.get(key)
                        if target and source and source != target:
                            found_keys.add(key)
                            entries.append({
                                "source": source, "target": target,
                                "rel_dir": rel_dir,
                                "object_id": int(obj.path_id),
                                "field_path": f"{path}.messageText" if path else "messageText",
                                "kind": "scenario",
                            })
                    for name, value in node.items():
                        walk(value, f"{path}.{name}" if path else str(name))
                elif isinstance(node, list):
                    for index, value in enumerate(node):
                        walk(value, f"{path}[{index}]")
            walk(tree)
    missing = sorted(set(korean) - found_keys)
    manifest = {"format": 1, "source_language": "ja", "entries": entries,
                "build_report": {"ui_rows": sum(e["kind"] == "ui" for e in entries),
                                 "ui_raw_variants": ui_raw_variants,
                                 "ui_exact_old": ui_exact,
                                 "ui_raw_exact_old": ui_raw_exact,
                                 "ui_old_source_aliases": ui_old_aliases,
                                 "ui_changed_source_skipped": ui_changed_source,
                                 "ui_missing_hint": ui_missing_hint,
                                 "scenario_rows": sum(e["kind"] == "scenario" for e in entries),
                                 "scenario_keys_unmatched": len(missing),
                                 "scenario_unmatched_examples": missing[:30]}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return manifest["build_report"]


def merge_manifests(inputs: list[Path], output: Path) -> dict[str, Any]:
    seen: set[tuple[Any, ...]] = set()
    merged: list[dict[str, Any]] = []
    reports = []
    for path in inputs:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("format") != 1 or manifest.get("source_language") != "ja":
            raise ValueError(f"Unsupported manifest: {path}")
        reports.append({"path": str(path), **manifest.get("build_report", {})})
        for entry in manifest["entries"]:
            key = (entry["source"], entry["target"], entry["rel_dir"],
                   entry["object_id"], entry["field_path"])
            if key not in seen:
                seen.add(key)
                merged.append(entry)
    result = {"format": 1, "source_language": "ja", "entries": merged,
              "build_report": {"reference_manifests": reports,
                               "merged_entries": len(merged)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return {"merged_entries": len(merged), "reference_manifests": len(reports)}


def choose_translation(candidates: list[dict[str, Any]], rel_dir: str, object_id: int,
                       field_path: str) -> tuple[str | None, str]:
    targets = {entry["target"] for entry in candidates}
    if len(targets) == 1:
        return next(iter(targets)), "source"
    for rank, matches in (
        ("exact_hint", [e for e in candidates if e["rel_dir"] == rel_dir and e["object_id"] == object_id and e["field_path"] == field_path]),
        ("path_hint", [e for e in candidates if e["rel_dir"] == rel_dir and e["field_path"] == field_path]),
        ("file_hint", [e for e in candidates if e["rel_dir"] == rel_dir]),
    ):
        choices = {entry["target"] for entry in matches}
        if len(choices) == 1:
            return next(iter(choices)), rank
    return None, "ambiguous"


def scan_bundle(bundle: Path, rel_dir: str, by_source: dict[str, list[dict[str, Any]]],
                *, save: bool, logo_bundle: Path | None = None) -> tuple[bytes | None, dict[str, Any]]:
    # Loading bytes avoids a persistent Windows file handle during backup/replace.
    env = UnityPy.load(bundle.read_bytes())
    stats: dict[str, Any] = {"file": display_path(bundle), "matched": 0, "changed": 0,
                             "ambiguous": [], "methods": defaultdict(int)}
    for obj in env.objects:
        if obj.type.name != "MonoBehaviour":
            continue
        try:
            tree = obj.read_typetree()
        except Exception:
            continue
        edits: list[tuple[str, str]] = []
        for field_path, source in string_fields(tree):
            candidates = by_source.get(source)
            if not candidates:
                continue
            if not is_display_field(rel_dir, field_path, tree.get("m_Name", "")):
                stats["protected_fields"] = stats.get("protected_fields", 0) + 1
                continue
            target, method = choose_translation(candidates, rel_dir, int(obj.path_id), field_path)
            if target is None:
                # Generic English tokens are often repeated in untranslated fields.
                # Without a unique location match they cannot be translated safely.
                if source in {"...", "─", "All", "!", "Hmph.", "Descend", "Level", "Species"}:
                    stats["generic_unmatched"] = stats.get("generic_unmatched", 0) + 1
                    continue
                stats["ambiguous"].append({"object_id": int(obj.path_id), "field_path": field_path, "source": source})
                continue
            stats["matched"] += 1
            stats["methods"][method] += 1
            if target != source:
                edits.append((field_path, target))
        if save and edits:
            for field_path, target in edits:
                set_field(tree, field_path, target)
            obj.save_typetree(tree)
        stats["changed"] += len(edits)
    stats["methods"] = dict(stats["methods"])
    stats["text_changed"] = stats["changed"]
    if logo_bundle and rel_dir == "asset_bundle_variant/title":
        source_env = UnityPy.load(logo_bundle.read_bytes())
        source_logo = next((o.read() for o in source_env.objects if o.type.name == "Texture2D"
                            and o.read().m_Name == "Title_GameLogo_B"), None)
        target_logo_obj = next((o for o in env.objects if o.type.name == "Texture2D"
                                and o.read().m_Name == "Title_GameLogo_B"), None)
        if source_logo is None or target_logo_obj is None:
            raise ValueError("Title logo texture not found")
        target_logo = target_logo_obj.read()
        if (source_logo.m_Width, source_logo.m_Height) != (target_logo.m_Width, target_logo.m_Height):
            raise ValueError("Title logo dimensions differ")
        source_object = next(o for o in source_env.objects if o.type.name == "Texture2D"
                             and o.read().m_Name == "Title_GameLogo_B")
        if source_object.read_typetree() != target_logo_obj.read_typetree():
            stats["logo_changed"] = 1
            stats["changed"] += 1
            if save:
                target_logo_obj.save_typetree(source_object.read_typetree())
    return (env.file.save() if save and stats["changed"] else None), stats


def scan_font_bundle(bundle: Path, source_bundle: Path, *, save: bool) -> tuple[bytes | None, dict[str, Any]]:
    """Transfer Korean TMP glyph data into the installed Japanese font bundle."""
    env = UnityPy.load(bundle.read_bytes())
    source = UnityPy.load(source_bundle.read_bytes())
    def named_obj(objects: Any, kind: str, name: str) -> Any:
        return next((o for o in objects if o.type.name == kind and o.read().m_Name == name), None)
    src_font = named_obj(source.objects, "MonoBehaviour", "UtrpgFont_SDF")
    dst_font = named_obj(env.objects, "MonoBehaviour", "UtrpgFont_SDF")
    src_atlas = named_obj(source.objects, "Texture2D", "UtrpgFont_SDF Atlas")
    dst_atlas = named_obj(env.objects, "Texture2D", "UtrpgFont_SDF Atlas")
    dst_material = named_obj(env.objects, "Material", "UtrpgFont_SDF Material")
    if any(o is None for o in (src_font, dst_font, src_atlas, dst_atlas, dst_material)):
        raise ValueError("Korean or Japanese TMP font objects are missing")
    src_tree = src_font.read_typetree()
    dst_tree = dst_font.read_typetree()
    if len(src_tree["m_CharacterTable"]) < 11000:
        raise ValueError("Korean font glyph table is incomplete")
    korean = {row["m_Unicode"] for row in src_tree["m_CharacterTable"]}
    if not any(0xAC00 <= code <= 0xD7A3 for code in korean):
        raise ValueError("Korean glyphs are missing")
    # Preserve the installed Japanese asset identities and its native Font objects.
    src_tree["material"] = {"m_FileID": 0, "m_PathID": int(dst_material.path_id)}
    src_tree["m_AtlasTextures"] = [{"m_FileID": 0, "m_PathID": int(dst_atlas.path_id)}]
    changed = src_tree["m_CharacterTable"] != dst_tree["m_CharacterTable"]
    stats = {"file": display_path(bundle), "matched": 0, "changed": int(changed),
             "ambiguous": [], "methods": {}, "text_changed": 0,
             "font_changed": int(changed)}
    if not changed or not save:
        return None, stats
    dst_font.save_typetree(src_tree)
    # Use typetree to preserve the source's complete atlas format and inline pixels.
    dst_atlas.save_typetree(src_atlas.read_typetree())
    material = dst_material.read_typetree()
    for name, props in material["m_SavedProperties"]["m_TexEnvs"]:
        if name == "_MainTex":
            props["m_Texture"] = {"m_FileID": 0, "m_PathID": int(dst_atlas.path_id)}
    dst_material.save_typetree(material)
    return env.file.save(), stats


def apply_manifest(manifest_path: Path, game_root: Path, *, dry_run: bool,
                   report_path: Path, logo_bundle: Path | None = None,
                   font_bundle: Path | None = None) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != 1 or manifest.get("source_language") not in ("ja", "en"):
        raise ValueError("Unsupported manifest")
    windows = locate_windows(game_root)
    language = manifest["source_language"]
    if any(windows.rglob(f"lang.{language}.kor-backup-*")) or any(windows.rglob(f"fonts.{language}.kor-backup-*")):
        raise ValueError("이전 패치 백업이 있습니다. '백업 복원'에서 이전 설치 보고서(JSON)를 선택해 원복한 뒤 다시 검사하세요. 백업이나 보고서가 손상됐다면 원본 게임 파일을 복구해야 합니다.")
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in manifest["entries"]:
        if is_display_field(entry["rel_dir"], entry["field_path"]):
            by_source[entry["source"]].append(entry)
    files = sorted(windows.rglob(f"lang.{language}"))
    if font_bundle:
        files.append(windows / "asset_bundle_variant" / f"fonts.{language}")
    if not files:
        raise ValueError(f"No lang.{language} files under {windows}")
    prepared: list[tuple[Path, Path, Path]] = []
    reports: list[dict[str, Any]] = []
    try:
        for bundle in files:
            rel_dir = bundle.parent.relative_to(windows).as_posix()
            if bundle.name.startswith("fonts."):
                data, stats = scan_font_bundle(bundle, font_bundle, save=not dry_run)
            else:
                data, stats = scan_bundle(bundle, rel_dir, by_source, save=not dry_run,
                                          logo_bundle=logo_bundle)
            stats["rel_path"] = bundle.relative_to(windows).as_posix()
            reports.append(stats)
            if data is None:
                continue
            original_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
            backup = bundle.with_name(f"{bundle.name}.kor-backup-{original_sha[:16]}")
            if backup.exists():
                raise FileExistsError(f"Backup already exists: {display_path(backup)}")
            fd, name = tempfile.mkstemp(prefix=".lang-ja-", suffix=".tmp", dir=bundle.parent)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            staged = Path(name)
            prepared.append((bundle, staged, backup))
            # Validate in memory: loading the staged path would keep it locked on Windows.
            UnityPy.load(data)
            stats["original_sha256"] = original_sha
            stats["patched_sha256"] = hashlib.sha256(data).hexdigest()
            stats["backup"] = display_path(backup)
        summary = {"scanned_files": len(files), "changed_files": sum(bool(r["changed"]) for r in reports),
                   "patch_version": "3.2",
                   "field_policy": POLICY_VERSION,
                   "protected_fields": sum(r.get("protected_fields", 0) for r in reports),
                   "matched_fields": sum(r["matched"] for r in reports),
                   "changed_fields": sum(r["text_changed"] for r in reports),
                   "logo_changed": sum(r.get("logo_changed", 0) for r in reports),
                   "font_changed": sum(r.get("font_changed", 0) for r in reports),
                   "generic_unmatched": sum(r.get("generic_unmatched", 0) for r in reports),
                   "ambiguous_fields": sum(len(r["ambiguous"]) for r in reports),
                   "files": reports, "dry_run": dry_run, "installed": False}
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if dry_run:
            report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            return summary
        if not prepared:
            raise ValueError("No matching Japanese text found; game files were not changed")
        # Ensure the restore report is writable before changing any game file.
        report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        installed: list[tuple[Path, Path]] = []
        current: Path | None = None
        try:
            for bundle, staged, backup in prepared:
                current = bundle
                bundle.rename(backup)
                try:
                    os.replace(staged, bundle)
                except Exception:
                    backup.rename(bundle)
                    raise
                installed.append((bundle, backup))
            summary["installed"] = True
            report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            rollback_errors = []
            for bundle, backup in reversed(installed):
                try:
                    bundle.unlink(missing_ok=True)
                    backup.rename(bundle)
                except Exception as rollback_exc:
                    rollback_errors.append(f"{display_path(bundle)}: {rollback_exc}")
            state = ("이미 바뀐 파일은 모두 원본으로 되돌렸습니다." if not rollback_errors else
                     "일부 파일을 되돌리지 못했습니다. Steam '게임 파일 무결성 검사'로 원본을 복구하세요: "
                     + "; ".join(rollback_errors))
            raise RuntimeError(f"파일 교체 실패: {display_path(current) if current else '-'} "
                               f"({type(exc).__name__}: {exc}). {state}") from exc
        return summary
    finally:
        for _, staged, _ in prepared:
            staged.unlink(missing_ok=True)


def restore_from_report(game_root: Path, report_path: Path) -> dict[str, Any]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not report.get("installed") or report.get("restored"):
        raise ValueError("The report does not describe an active installation")
    windows = locate_windows(game_root).resolve()
    targets: list[tuple[Path, Path]] = []
    for row in report["files"]:
        if not row.get("changed"):
            continue
        bundle = (windows / row["rel_path"]).resolve()
        if not bundle.is_relative_to(windows):
            raise ValueError(f"Invalid report path: {row['rel_path']}")
        backup = bundle.with_name(f"{bundle.name}.kor-backup-{row['original_sha256'][:16]}")
        if not bundle.is_file() or not backup.is_file():
            raise FileNotFoundError(f"Patch or backup missing: {display_path(bundle)}")
        if hashlib.sha256(bundle.read_bytes()).hexdigest() != row["patched_sha256"]:
            raise ValueError(f"Patched file changed since install: {display_path(bundle)}")
        if hashlib.sha256(backup.read_bytes()).hexdigest() != row["original_sha256"]:
            raise ValueError(f"Backup changed since install: {display_path(backup)}")
        targets.append((bundle, backup))
    swapped: list[tuple[Path, Path, Path]] = []
    try:
        for bundle, backup in targets:
            fd, name = tempfile.mkstemp(prefix=".lang-ja-patched-", suffix=".tmp", dir=bundle.parent)
            os.close(fd)
            temporary = Path(name)
            temporary.unlink()
            bundle.rename(temporary)
            try:
                backup.rename(bundle)
            except Exception:
                temporary.rename(bundle)
                raise
            swapped.append((bundle, backup, temporary))
    except Exception:
        for bundle, backup, temporary in reversed(swapped):
            bundle.rename(backup)
            temporary.rename(bundle)
        raise
    for _, _, temporary in swapped:
        temporary.unlink()
    report["restored"] = True
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"restored_files": len(swapped)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--old-game", type=Path, required=True)
    build.add_argument("--ui-tsv", type=Path, required=True)
    build.add_argument("--scenario-tsv", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    merge = sub.add_parser("merge")
    merge.add_argument("--inputs", type=Path, nargs="+", required=True)
    merge.add_argument("--out", type=Path, required=True)
    for name in ("scan", "apply"):
        action = sub.add_parser(name)
        action.add_argument("--game", type=Path, required=True)
        action.add_argument("--manifest", type=Path, required=True)
        action.add_argument("--report", type=Path, required=True)
    restore = sub.add_parser("restore")
    restore.add_argument("--game", type=Path, required=True)
    restore.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        print(json.dumps(build_manifest(args.ui_tsv, args.scenario_tsv, args.old_game, args.out), ensure_ascii=False, indent=2))
    elif args.command == "merge":
        print(json.dumps(merge_manifests(args.inputs, args.out), ensure_ascii=False, indent=2))
    elif args.command == "restore":
        print(json.dumps(restore_from_report(args.game, args.report), ensure_ascii=False, indent=2))
    else:
        summary = apply_manifest(args.manifest, args.game, dry_run=args.command == "scan", report_path=args.report)
        print(json.dumps({key: value for key, value in summary.items() if key != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
