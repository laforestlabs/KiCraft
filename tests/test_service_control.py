from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from kicraft.server import service_control as service


def test_checkout_owner_never_starts_both_launchers(monkeypatch, tmp_path):
    marker = tmp_path / ".config/kicraft/user-service-checkout"
    checkout = tmp_path / "serving"
    checkout.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(checkout)
    monkeypatch.delenv("KICRAFT_USER_SERVICE", raising=False)
    assert not service.unmanaged_launch("web")

    marker.parent.mkdir(parents=True)
    marker.write_text(f"{checkout}\n")
    assert service.unmanaged_launch("web")
    assert service.unmanaged_launch("build_worker")

    monkeypatch.setenv("KICRAFT_USER_SERVICE", "web")
    assert not service.unmanaged_launch("web")
    with pytest.raises(RuntimeError, match="no matching checkout ownership"):
        service.unmanaged_launch("build_worker")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="no matching checkout ownership"):
        service.unmanaged_launch("web")


@pytest.mark.parametrize(("status", "body", "healthy"), [
    (200, b"ok\n", True), (200, b"not KiCraft", False), (302, b"ok\n", False),
])
def test_http_liveness_requires_the_expected_endpoint(status, body, healthy):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.path == service.HEALTH_PATH
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.handle_request)
        worker.start()
        try:
            assert service.local_web_healthy(server.server_port) is healthy
        finally:
            worker.join(4)
