from __future__ import annotations

import http.server
import functools
import socket
from pathlib import Path

SERVED_EXTENSIONS = {".ply", ".spz", ".splat"}


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def serve_directory(
    directory: str | Path,
    host: str = "0.0.0.0",
    port: int = 8080,
) -> None:
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")

    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(directory)
    )

    files = sorted(
        p for p in directory.iterdir() if p.suffix.lower() in SERVED_EXTENSIONS
    )

    local_ip = get_local_ip()

    print(f"Serving {directory} on http://{host}:{port}")
    print(f"Local network: http://{local_ip}:{port}")
    print()

    if files:
        print("Available files:")
        for f in files:
            print(f"  http://{local_ip}:{port}/{f.name}")
    else:
        print("No PLY/SPZ/splat files found in directory.")

    print()

    with http.server.HTTPServer((host, port), handler) as server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server.")
