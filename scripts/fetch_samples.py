"""OV-M3D-ийн лицензтэй sample медиа татах, шалгах хэрэгсэл."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "assets" / "samples_manifest.json"
DEFAULT_DEST = ROOT / "assets" / "samples"
USER_AGENT = "OV-M3D-SampleFetcher/1.0 (https://github.com/JinLight0818/OV-M3D)"
CATEGORIES = ("indoor_objects", "outdoor_street", "video_walkthrough", "benchmark_rgbd")
TYPES = ("image", "video", "external_dataset")
PLACEHOLDER = "VERIFY_URL"
CHUNK = 64 * 1024
PROBE_BYTES = 4096


class ManifestError(ValueError):
    pass


def _magic(data):
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"AVI ":
        return "avi"
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"  # WebM, MKV, MKA
    return None


def _expected_magic(content_type):
    return {
        "image/jpeg": "jpeg", "image/jpg": "jpeg", "image/png": "png",
        "image/webp": "webp", "video/webm": "webm", "video/x-matroska": "webm",
        "video/mp4": "mp4", "video/avi": "avi", "video/x-msvideo": "avi",
    }.get(str(content_type).lower())


def _html(data):
    head = data[:512].lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html") \
        or b"<head" in head


def _validate_file(path, item):
    with Path(path).open("rb") as stream:
        data = stream.read(PROBE_BYTES)
    if _html(data):
        raise ManifestError("HTML magic bytes")
    expected = _expected_magic(item["expected_content_type"])
    actual = _magic(data)
    if expected and actual != expected:
        raise ManifestError(f"Magic mismatch: {actual!r} != {expected!r}")


def _total_size(response):
    content_range = response.headers.get("Content-Range", "")
    match = re.search(r"/(\d+)$", content_range)
    if match:
        return int(match.group(1))
    length = response.headers.get("Content-Length")
    if length and length.isdigit():
        return int(length)
    return None


def _request(url, *, headers=None, timeout=30.0, retries=3):
    merged = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if headers:
        merged.update(headers)
    last = None
    for attempt in range(max(1, retries)):
        try:
            return urlopen(Request(url, headers=merged), timeout=timeout)
        except HTTPError as exc:
            last = exc
            if exc.code not in (403, 408, 429, 500, 502, 503, 504):
                raise
        except (URLError, TimeoutError) as exc:
            last = exc
        if attempt + 1 < max(1, retries):
            time.sleep(0.5 * (2 ** attempt))
    if last is not None:
        raise last
    raise OSError("HTTP хүсэлт амжилтгүй")


def load_manifest(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"Manifest уншигдсангүй: {exc}") from exc
    validate_manifest(data)
    return data


def validate_manifest(data):
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ManifestError("Manifest schema_version 1 байна.")
    items = data.get("items")
    if not isinstance(items, list) or not items:
        raise ManifestError("Manifest items хоосон байна.")
    seen = set()
    for item in items:
        if not isinstance(item, dict):
            raise ManifestError("Manifest item объект байна.")
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ManifestError("Item id хоосон байна.")
        if item_id in seen:
            raise ManifestError(f"Давхардсан id: {item_id}")
        seen.add(item_id)
        if item.get("category") not in CATEGORIES:
            raise ManifestError(f"Category буруу: {item.get('category')}")
        kind = item.get("type")
        if kind not in TYPES:
            raise ManifestError(f"Type буруу: {kind}")
        for field in ("license", "license_url", "author", "source_page"):
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ManifestError(f"{item_id}: {field} хоосон байна.")
        if kind == "external_dataset":
            if item.get("downloadable", True) is not False:
                raise ManifestError(f"{item_id}: external_dataset downloadable=false байна.")
            if not item.get("instructions_url"):
                raise ManifestError(f"{item_id}: instructions_url хоосон байна.")
            continue
        filename = item.get("filename")
        if not isinstance(filename, str) or not filename:
            raise ManifestError(f"{item_id}: filename хоосон байна.")
        path = Path(filename)
        if path.is_absolute() or ".." in path.parts:
            raise ManifestError(f"{item_id}: filename аюултай зам байна.")
        url = item.get("url")
        if not isinstance(url, str) or not url:
            raise ManifestError(f"{item_id}: url хоосон байна.")
        if url != PLACEHOLDER and not url.startswith(("https://", "http://")):
            raise ManifestError(f"{item_id}: url http(s) биш байна.")
        if not isinstance(item.get("max_bytes"), int) or item["max_bytes"] <= 0:
            raise ManifestError(f"{item_id}: max_bytes эерэг бүхэл тоо байна.")
        if not item.get("expected_content_type"):
            raise ManifestError(f"{item_id}: expected_content_type хоосон байна.")
    return True


def select_items(manifest, categories=(), only=()):
    selected = []
    for item in manifest["items"]:
        if categories and item["category"] not in categories:
            continue
        if only and item["id"] not in only:
            continue
        selected.append(item)
    return selected


def probe_item(item, timeout=30.0, retries=3):
    """HEAD-гүйгээр эхний 4KB-аас MIME, magic, хэмжээг шалгана."""
    if item["url"] == PLACEHOLDER:
        return {"status": "unverified", "reason": "VERIFY_URL placeholder",
                "content_type": None, "bytes": None, "final_url": None}
    try:
        response = _request(item["url"], headers={"Range": f"bytes=0-{PROBE_BYTES - 1}"},
                            timeout=timeout, retries=retries)
        try:
            data = response.read(PROBE_BYTES)
            content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            total = _total_size(response)
            final_url = response.geturl()
        finally:
            response.close()
    except Exception as exc:
        return {"status": "invalid", "reason": f"{type(exc).__name__}: {exc}",
                "content_type": None, "bytes": None, "final_url": None}
    reason = None
    if content_type.startswith("text/") or content_type in ("application/xhtml+xml",):
        reason = f"HTML/text content-type: {content_type}"
    elif _html(data):
        reason = "HTML magic bytes"
    elif total is not None and total > item["max_bytes"]:
        reason = f"Хэт том: {total} > {item['max_bytes']}"
    expected = _expected_magic(item["expected_content_type"])
    actual = _magic(data)
    if reason is None and expected and actual != expected:
        reason = f"Magic mismatch: {actual!r} != {expected!r}"
    if reason is None and content_type and content_type not in (
            item["expected_content_type"].lower(), "application/octet-stream",
            "binary/octet-stream"):
        reason = f"Content-Type mismatch: {content_type}"
    return {
        "status": "invalid" if reason else "valid",
        "reason": reason,
        "content_type": content_type,
        "bytes": total,
        "final_url": final_url,
    }


def _write_report(path, manifest_path, results):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "items": results,
    }
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)
    return path


def download_item(item, dest, *, force=False, timeout=30.0, retries=3):
    if item["type"] == "external_dataset":
        return {"id": item["id"], "status": "skipped",
                "reason": "external_dataset", "path": None}
    if item["url"] == PLACEHOLDER:
        return {"id": item["id"], "status": "unverified",
                "reason": "VERIFY_URL placeholder", "path": None}
    dest = Path(dest)
    final = dest / item["filename"]
    part = final.with_name(final.name + ".part")
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists() and not force:
        return {"id": item["id"], "status": "skipped", "reason": "exists",
                "path": str(final)}
    if force:
        part.unlink(missing_ok=True)
    offset = part.stat().st_size if part.exists() and not force else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        response = _request(item["url"], headers=headers, timeout=timeout,
                            retries=retries)
        try:
            status = getattr(response, "status", None)
            content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            total = _total_size(response)
            if content_type.startswith("text/") or content_type in ("application/xhtml+xml",):
                part.unlink(missing_ok=True)
                return {"id": item["id"], "status": "invalid",
                        "reason": f"HTML content-type: {content_type}", "path": None}
            if total is not None and total > item["max_bytes"]:
                part.unlink(missing_ok=True)
                return {"id": item["id"], "status": "invalid",
                        "reason": f"Хэт том: {total} > {item['max_bytes']}", "path": None}
            mode = "ab" if status == 206 and offset else "wb"
            first = True
            with part.open(mode) as stream:
                while True:
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    if first:
                        first = False
                        if _html(chunk):
                            raise ManifestError("HTML magic bytes")
                        if offset == 0:
                            expected = _expected_magic(item["expected_content_type"])
                            actual = _magic(chunk)
                            if expected and actual != expected:
                                raise ManifestError(
                                    f"Magic mismatch: {actual!r} != {expected!r}")
                    stream.write(chunk)
                    if part.stat().st_size > item["max_bytes"]:
                        raise ManifestError("Хэт том файл")
        finally:
            response.close()
        if part.stat().st_size > item["max_bytes"]:
            part.unlink(missing_ok=True)
            return {"id": item["id"], "status": "invalid",
                    "reason": "max_bytes хэтэрсэн", "path": None}
        _validate_file(part, item)
        if item.get("sha256"):
            digest = hashlib.sha256(part.read_bytes()).hexdigest()
            if digest.lower() != item["sha256"].lower():
                part.unlink(missing_ok=True)
                return {"id": item["id"], "status": "invalid",
                        "reason": "sha256 mismatch", "path": None}
        part.replace(final)
        return {"id": item["id"], "status": "downloaded", "reason": "ok",
                "path": str(final)}
    except Exception as exc:
        if isinstance(exc, ManifestError):
            part.unlink(missing_ok=True)
        return {"id": item["id"], "status": "invalid",
                "reason": f"{type(exc).__name__}: {exc}", "path": None}


def run(manifest_path, dest, *, categories=(), only=(), force=False,
        validate_only=False, allow_placeholders=False, timeout=30.0, retries=3,
        report=None):
    manifest = load_manifest(manifest_path)
    items = select_items(manifest, categories, only)
    if not items:
        raise ManifestError("Сонгосон sample байхгүй.")
    results = []
    for item in items:
        if item["type"] == "external_dataset":
            results.append({"id": item["id"], "status": "skipped",
                            "reason": "external_dataset"})
            continue
        if item["url"] == PLACEHOLDER and not allow_placeholders:
            results.append({"id": item["id"], "status": "unverified",
                            "reason": "VERIFY_URL placeholder"})
            continue
        if validate_only:
            results.append({"id": item["id"], **probe_item(item, timeout, retries)})
        else:
            results.append(download_item(item, dest, force=force,
                                         timeout=timeout, retries=retries))
    report_path = Path(report) if report else Path(dest) / "download_report.json"
    _write_report(report_path, manifest_path, results)
    for result in results:
        print(f"{result['status']:10s} {result['id']}  {result.get('reason', '')}")
    bad = [r for r in results if r["status"] == "invalid"]
    return 0 if not bad else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--category", action="append", choices=CATEGORIES)
    parser.add_argument("--only", action="append")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--allow-placeholders", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    try:
        return run(args.manifest, args.dest, categories=args.category or (),
                   only=args.only or (), force=args.force,
                   validate_only=args.validate_only,
                   allow_placeholders=args.allow_placeholders,
                   timeout=args.timeout, retries=args.retries,
                   report=args.report)
    except (ManifestError, OSError, ValueError) as exc:
        print(f"Алдаа: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
