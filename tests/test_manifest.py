"""Manifest, downloader, range/HTML validation, demo generator тестүүд."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from scripts import fetch_samples, generate_demo_media

UA = fetch_samples.USER_AGENT
PNG = cv2.imencode(".png", np.zeros((4, 4, 3), np.uint8))[1].tobytes()
WEBM = b"\x1a\x45\xdf\xa3" + b"\x00" * 64


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.server.requests.append((self.path, dict(self.headers.items())))
        path = self.path.split("?", 1)[0]
        if path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/sample.png")
            self.end_headers()
            return
        if path == "/html":
            body, content_type, status = b"<html><body>error</body></html>", "text/html", 200
        elif path == "/sample.webm":
            body, content_type, status = WEBM, "video/webm", 200
        elif path == "/range.bin":
            range_header = self.headers.get("Range", "")
            if range_header == "bytes=4-":
                body, status = PNG[4:], 206
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 4-{len(PNG) - 1}/{len(PNG)}")
            else:
                body, status = PNG, 200
                self.send_response(status)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        else:
            body, content_type, status = PNG, "image/png", 200
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def server():
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    except PermissionError as exc:
        pytest.skip(f"Loopback HTTP server ажиллуулах эрх хүрэлцэхгүй: {exc}")
    httpd.requests = []
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", httpd
    finally:
        httpd.shutdown()
        thread.join(timeout=2)
        httpd.server_close()


def item(name, url, *, kind="image", content_type="image/png", filename=None, **extra):
    value = {
        "id": name, "category": "indoor_objects", "type": kind,
        "filename": filename or f"{name}.png", "url": url,
        "source_page": "https://example.test/source",
        "author": "Test Author", "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution_required": True, "expected_content_type": content_type,
        "max_bytes": 100000, "sha256": None, "intrinsics": None,
    }
    value.update(extra)
    return value


def write_manifest(path, items):
    path.write_text(json.dumps({"schema_version": 1, "items": items}), encoding="utf-8")
    return path


def test_manifest_schema_and_duplicate_ids(tmp_path):
    item_a = item("a", "https://example.test/a.png")
    data = {"schema_version": 1, "items": [item_a, dict(item_a)]}
    with pytest.raises(fetch_samples.ManifestError):
        fetch_samples.validate_manifest(data)
    missing = item("b", "https://example.test/b.png")
    missing["license"] = ""
    with pytest.raises(fetch_samples.ManifestError):
        fetch_samples.validate_manifest({"schema_version": 1, "items": [missing]})


def test_downloader_uses_explicit_user_agent(server, tmp_path):
    base, httpd = server
    manifest = write_manifest(tmp_path / "manifest.json",
                              [item("ua", f"{base}/sample.png")])
    result = fetch_samples.run(manifest, tmp_path / "samples",
                               report=tmp_path / "report.json")
    assert result == 0
    assert (tmp_path / "samples/ua.png").read_bytes() == PNG
    assert any(headers.get("User-Agent") == UA for _, headers in httpd.requests)


def test_html_and_bad_magic_are_rejected(server, tmp_path):
    base, _ = server
    manifest = write_manifest(tmp_path / "manifest.json",
                              [item("html", f"{base}/html", content_type="image/png"),
                               item("bad", f"{base}/sample.webm",
                                    content_type="image/png")])
    assert fetch_samples.run(manifest, tmp_path / "samples",
                             validate_only=True,
                             report=tmp_path / "report.json") == 1
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert {entry["status"] for entry in report["items"]} == {"invalid"}
    assert not (tmp_path / "samples").exists()


def test_range_resume_and_force(server, tmp_path):
    base, httpd = server
    dest = tmp_path / "samples"
    dest.mkdir()
    manifest = write_manifest(tmp_path / "manifest.json",
                              [item("resume", f"{base}/range.bin")])
    (dest / "resume.png.part").write_bytes(PNG[:4])
    assert fetch_samples.run(manifest, dest, report=tmp_path / "report.json") == 0
    assert (dest / "resume.png").read_bytes() == PNG
    assert (dest / "resume.png.part").exists() is False
    assert any(headers.get("Range") == "bytes=4-" for _, headers in httpd.requests)
    before = len(httpd.requests)
    assert fetch_samples.run(manifest, dest, report=tmp_path / "report.json") == 0
    assert len(httpd.requests) == before
    assert fetch_samples.run(manifest, dest, force=True,
                             report=tmp_path / "report.json") == 0
    assert len(httpd.requests) > before


def test_webm_magic_and_external_dataset_skip(server, tmp_path):
    base, _ = server
    video = item("video", f"{base}/sample.webm", kind="video",
                 content_type="video/webm", filename="video/clip.webm")
    external = item("bench", None, kind="external_dataset",
                    downloadable=False, filename=None,
                    expected_content_type=None, max_bytes=None,
                    instructions_url="https://example.test/bench")
    manifest = write_manifest(tmp_path / "manifest.json", [video, external])
    assert fetch_samples.run(manifest, tmp_path / "samples",
                             report=tmp_path / "report.json") == 0
    assert (tmp_path / "samples/video/clip.webm").read_bytes() == WEBM
    assert fetch_samples.run(manifest, tmp_path / "samples",
                             validate_only=True,
                             report=tmp_path / "report2.json") == 0


def test_mock_demo_and_attribution(tmp_path):
    manifest = write_manifest(tmp_path / "manifest.json", [
        item("sample_one", "https://example.test/one.png"),
        item("sample_two", "https://example.test/two.png"),
    ])
    docs = tmp_path / "docs"
    readme = tmp_path / "README.md"
    readme.write_text(
        "intro\n\n<!-- BEGIN_SAMPLE_ATTRIBUTION -->\nold\n"
        "<!-- END_SAMPLE_ATTRIBUTION -->\n", encoding="utf-8")
    outputs = generate_demo_media.generate(
        manifest, tmp_path / "samples", docs, readme, mock=True)
    assert outputs
    assert (docs / "sample_one.png").is_file()
    gif = docs / "ov-m3d-demo.gif"
    assert gif.is_file() and gif.stat().st_size <= 5 * 1024 * 1024
    demo = json.loads((docs / "demo_manifest.json").read_text(encoding="utf-8"))
    assert demo["mode"] == "mock"
    text = readme.read_text(encoding="utf-8")
    assert "BEGIN_SAMPLE_ATTRIBUTION" in text and "END_SAMPLE_ATTRIBUTION" in text
    assert "Test Author" in text and "CC BY 4.0" in text
    assert "https://example.test/source" in text


def test_demo_without_models_exits_with_export_command(tmp_path, capsys):
    manifest = write_manifest(tmp_path / "manifest.json",
                              [item("sample", "https://example.test/a.png")])
    config = tmp_path / "config.yaml"
    config.write_text(
        "detector:\n  ir_path: /nonexistent/detector.xml\n"
        "depth:\n  ir_path: /nonexistent/depth.xml\n", encoding="utf-8")
    code = generate_demo_media.main([
        "--manifest", str(manifest), "--samples", str(tmp_path / "samples"),
        "--out", str(tmp_path / "docs"), "--readme", str(tmp_path / "README.md"),
        "--config", str(config),
    ])
    assert code == 1
    out = capsys.readouterr()
    assert "python -m src.models.export_openvino" in out.err
