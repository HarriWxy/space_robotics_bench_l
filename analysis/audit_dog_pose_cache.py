"""Read-only inventory of lunar terrain bakes and local replay dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from collections import defaultdict
from pathlib import Path

_KEY = re.compile(r"[0-9a-f]{64}")
_REFERENCE = re.compile(rb"dog_pose_terrain/([0-9a-f]{64})(?:/|\b)")
_TEXT = {".json", ".yaml", ".yml", ".txt", ".usda", ".sh", ".py"}
_REQUIRED = {
    "surface.json",
    "terrain.usdc",
    "surface_detail/albedo.png",
    "surface_detail/normal.png",
}
_ALLOWED = _REQUIRED | {
    f"surface_detail/{name}.png"
    for name in (
        "detail_grain",
        "detail_normal",
        "roughness",
        "mdl_ao",
        "distant_albedo",
        "distant_normal",
    )
}


def _references(roots: list[Path], cache: Path) -> dict[str, dict[str, list[str]]]:
    refs = defaultdict(lambda: defaultdict(list))

    def fail(error):
        raise error

    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for directory, dirs, files in os.walk(root, onerror=fail, followlinks=False):
            parent = Path(directory)
            for name in dirs + files:
                path = parent / name
                if path.is_symlink():
                    target = path.resolve()
                    if target.is_relative_to(cache):
                        parts = target.relative_to(cache).parts
                        if not parts:
                            raise ValueError(f"Entire terrain cache linked from {path}")
                        refs[parts[0]]["links"].append(str(path))
                    continue
                if (
                    path.suffix not in _TEXT
                    or name.endswith(".pose.json")
                    or not path.is_file()
                ):
                    continue
                kind = "manifests" if name == "manifest.json" else "records"
                for key in set(_REFERENCE.findall(path.read_bytes())):
                    refs[key.decode()][kind].append(str(path))
    return refs


def _inventory(entry: Path) -> tuple[int, bool]:
    """Count allocated bytes without following links. Flag unfamiliar publications."""
    size = 0
    files = set()
    directories = set()
    ordinary = True
    for path in [entry, *entry.rglob("*")]:
        info = path.lstat()
        size += info.st_blocks * 512
        if stat.S_ISDIR(info.st_mode):
            directories.add(path.relative_to(entry).as_posix())
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            files.add(path.relative_to(entry).as_posix())
        else:
            ordinary = False
    if not ordinary or "current.json" not in files:
        return size, False
    try:
        head = json.loads((entry / "current.json").read_bytes())
        generation = head["generation_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", generation):
            return size, False
        base = f"generations/{generation}"
        if directories != {".", "generations", base, f"{base}/surface_detail"}:
            return size, False
        index = f"{base}/.srb-publication.json"
        raw = (entry / index).read_bytes()
        publication = json.loads(raw)
        members = publication["members"]
        valid = (
            head["schema"] == publication["schema"] == "srb-publication/1"
            and hashlib.sha256(raw).hexdigest() == head["manifest_sha256"]
            and publication["generation_id"] == generation
            and _REQUIRED <= set(members) <= _ALLOWED
            and files
            == {"current.json", index, *(f"{base}/{name}" for name in members)}
            and all(
                (entry / base / name).stat().st_size == member["size_bytes"]
                for name, member in members.items()
            )
        )
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return size, False
    return size, valid


def audit(cache: Path, roots: list[Path]) -> list[dict]:
    """List whole cache entries. Keep in-use, malformed and linked entries separate."""
    if cache.is_symlink() or not cache.is_dir() or cache.name != "dog_pose_terrain":
        raise ValueError(f"Expected a dog_pose_terrain directory at {cache}")
    refs = _references(roots, cache.resolve())
    rows = []
    for entry in sorted(cache.iterdir()):
        key = entry.name
        if not _KEY.fullmatch(key):
            continue
        if entry.is_symlink() or not entry.is_dir():
            size, valid = entry.lstat().st_blocks * 512, False
        else:
            size, valid = _inventory(entry)
        uses = refs.get(key, {})
        if not valid or any(cache.glob(f".{key}.*.lock")):
            group = "inspect"
        elif "manifests" in uses or "links" in uses:
            group = "keep"
        elif "records" in uses:
            group = "recorded"
        else:
            group = "unused"
        rows.append(
            {
                "path": str(entry),
                "allocated_bytes": size,
                "group": group,
                "references": {k: sorted(v) for k, v in uses.items()},
            }
        )
    return rows


def markdown(rows: list[dict]) -> str:
    title = {
        "unused": "未查到引用，可优先考虑清理",
        "recorded": "仅在辅助文件中出现，先确认旧试验是否需要复用",
        "keep": "采集清单或软链接仍引用，建议保留",
        "inspect": "有锁、链接或目录结构异常，保留并人工核对",
    }
    lines = [
        "# 机器狗月面地形缓存",
        "",
        "只读检查。占用按文件系统分配的空间计算。清理前先停采集和预览，并核对扫描范围外的任务。",
        "每一行代表一个完整的缓存目录。保留需要重放的旧场景，勿单独移走其中的贴图、USD 或索引。",
    ]
    for group, label in title.items():
        items = [row for row in rows if row["group"] == group]
        gib = sum(row["allocated_bytes"] for row in items) / 2**30
        lines.extend(["", f"## {label} · {len(items)} 项 · {gib:.2f} GiB", ""])
        for row in sorted(items, key=lambda x: -x["allocated_bytes"]):
            lines.append(f"- `{row['path']}`　{row['allocated_bytes'] / 2**20:.1f} MiB")
            for paths in row["references"].values():
                lines.extend(f"  - `{p}`" for p in paths)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/dog_pose_terrain"))
    parser.add_argument("--extra-logs", type=Path, action="append", default=[])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    roots = [Path("logs"), *args.extra_logs]
    rows = audit(args.cache, roots)
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        print(markdown(rows))
        print(
            "\n扫描了以下目录中的采集清单、软链接、配置与辅助记录，跳过逐帧标签和运行日志。\n"
        )
        print("\n".join(f"- `{x}`" for x in roots))


if __name__ == "__main__":
    main()
