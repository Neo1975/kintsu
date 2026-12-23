"""Piccolo server locale per la pagina di revisione. Risponde solo a questo computer."""

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from meshclean.core.errors import MeshcleanError

from .data import Detail, save_choices, write_json

STATIC = Path(__file__).parent / "static"
# Tipi scritti qui: su Windows il registro di sistema può associarne di sbagliati.
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".txt": "text/plain; charset=utf-8"}


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, folder: Path):
        self.folder = folder
        try:
            self.scene = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
            self.details = {view["name"]: Detail(folder, view["name"]) for view in self.scene["views"]}
        except (OSError, ValueError, KeyError) as exc:
            raise MeshcleanError(f"{folder} non contiene una revisione leggibile. Rifalla con --review.") from exc
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), Handler)
        self.address = f"127.0.0.1:{self.server_port}"

    def choose(self, index: int, defect: bool | None) -> dict:
        """Registra una scelta sull'originale. None torna alla scelta automatica."""
        with self.lock:
            holes = self.scene["views"][0]["holes"]
            if index not in range(len(holes)):
                raise ValueError("foro inesistente")
            hole = holes[index]
            hole["chosen"] = defect is not None
            hole["defect"] = hole["small"] if defect is None else bool(defect)
            save_choices(self.folder.parent / self.scene["choices"], self.scene["size_mm"], holes)
            write_json(self.folder / "scene.json", self.scene)
            return {"defect": hole["defect"], "chosen": hole["chosen"]}


class Handler(BaseHTTPRequestHandler):
    server: ReviewServer

    def log_message(self, *args) -> None:
        pass

    def reply(self, body: bytes, kind: str = "application/octet-stream", status: int = HTTPStatus.OK, **headers) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, value) -> None:
        self.reply(json.dumps(value, allow_nan=False).encode(), "application/json")

    def allowed(self) -> bool:
        """Altri siti aperti nel browser non devono poter leggere il modello né cambiare le scelte."""
        origin = self.headers.get("Origin")
        if self.headers.get("Host") == self.server.address and origin in (None, f"http://{self.server.address}"):
            return True
        self.send_error(HTTPStatus.FORBIDDEN)
        return False

    def do_GET(self) -> None:
        if not self.allowed():
            return
        url = urlsplit(self.path)
        if url.path == "/scene":
            return self.reply_json(self.server.scene)
        if url.path in ("/light", "/patch"):
            try:
                query = {key: values[0] for key, values in parse_qs(url.query).items()}
                detail = self.server.details[query["view"]]
                if url.path == "/light":
                    return self.reply((self.server.folder / f"{query['view']}_light.bin").read_bytes())
                values = np.array([float(query[key]) for key in "xyzr"])
                if not np.isfinite(values).all() or values[3] <= 0:
                    raise ValueError("zona non valida")
            except (KeyError, ValueError):
                return self.send_error(HTTPStatus.BAD_REQUEST)
            radius, body = detail.patch(values[:3], values[3])
            return self.reply(body, X_Radius=f"{radius:.6g}")
        path = (STATIC / (url.path.lstrip("/") or "index.html")).resolve()
        if path.is_relative_to(STATIC.resolve()) and path.is_file() and path.suffix in TYPES:
            return self.reply(path.read_bytes(), TYPES[path.suffix])
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self.allowed():
            return
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 10_000)) or b"{}")
            if self.path == "/choose":
                return self.reply_json(self.server.choose(body["hole"], body["defect"]))
        except (KeyError, TypeError, ValueError):
            return self.send_error(HTTPStatus.BAD_REQUEST)
        if self.path == "/done":
            self.reply_json({})
            # shutdown aspetta la fine del ciclo: da qui servirebbe un altro thread.
            threading.Thread(target=self.server.shutdown).start()
            return
        self.send_error(HTTPStatus.NOT_FOUND)


def open_review(folder: Path) -> None:
    """Apre la pagina e resta in attesa finché l'utente non ha finito."""
    with ReviewServer(Path(folder)) as server:
        url = f"http://{server.address}/"
        print(f"\nPagina di revisione: {url}\nSe il browser non si apre da solo, copia l'indirizzo. Per finire: «Ho finito» nella pagina, oppure Ctrl+C qui.", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    print(f"\nRevisione chiusa. Per riaprirla: python -m meshclean \"{folder}\"")
