import threading
import time
import urllib.request
from pathlib import Path

import pytest

from mlsharp_wrapper.server import get_local_ip, serve_directory


def test_get_local_ip():
    ip = get_local_ip()
    parts = ip.split(".")
    assert len(parts) == 4


def test_serve_directory_not_found():
    with pytest.raises(FileNotFoundError):
        serve_directory("/nonexistent/path")


@pytest.mark.timeout(10)
def test_serve_directory_serves_files(tmp_path):
    (tmp_path / "scene.ply").write_bytes(b"ply data here")
    (tmp_path / "other.txt").write_text("ignored")

    import http.server
    import socketserver

    port = 18234

    server_thread = threading.Thread(
        target=serve_directory, args=(tmp_path,), kwargs={"port": port}, daemon=True
    )
    server_thread.start()
    time.sleep(0.5)

    url = f"http://127.0.0.1:{port}/scene.ply"
    with urllib.request.urlopen(url) as resp:
        assert resp.read() == b"ply data here"

    url_txt = f"http://127.0.0.1:{port}/other.txt"
    with urllib.request.urlopen(url_txt) as resp:
        assert b"ignored" in resp.read()
