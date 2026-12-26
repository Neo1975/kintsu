"""Piccolo server locale per la pagina di revisione. Risponde solo a questo computer."""

import json
import threading
import webbrowser
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from meshclean.core.errors import MeshcleanError
from meshclean.core.seam import CHOICES

from .data import Detail, save_choices, write_json

STATIC = Path(__file__).parent / "static"
# Tipi scritti qui: su Windows il registro di sistema può associarne di sbagliati.
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".txt": "text/plain; charset=utf-8"}


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, folder: Path, rebuild: Callable[[Path], None]):
        self.folder, self.rebuild = folder, rebuild
        self.lock = threading.Lock()
        self.work = {"state": "idle", "error": None}
        try:
            self.load()
        except (OSError, ValueError, KeyError) as exc:
            raise MeshcleanError(f"{folder} non contiene una revisione leggibile. Rifalla con --review.") from exc
        super().__init__(("127.0.0.1", 0), Handler)
        self.address = f"127.0.0.1:{self.server_port}"

    def load(self) -> None:
        (self.folder / "job.json").stat()  # manca nelle revisioni fatte con le versioni precedenti
        scene = json.loads((self.folder / "scene.json").read_text(encoding="utf-8"))
        details = {view["name"]: Detail(self.folder, view["name"]) for view in scene["views"]}
        self.scene, self.details = scene, details

    def apply(self) -> None:
        """Avvia la riparazione con le scelte attuali. La pagina chiede ogni tanto a che punto è."""
        with self.lock:
            if self.work["state"] == "working":
                return
            self.work = {"state": "working", "error": None}
        self.worker = threading.Thread(target=self._apply)
        self.worker.start()

    def _apply(self) -> None:
        try:
            self.rebuild(self.folder)
            self.load()
            self.work = {"state": "idle", "error": None}
        except Exception as exc:  # qualunque errore va mostrato nella pagina, che altrimenti aspetterebbe per sempre
            print(f"\nERRORE: {exc}", flush=True)
            self.work = {"state": "failed", "error": str(exc) or type(exc).__name__}

    def choose(self, index: int, defect: bool | None) -> dict:
        """Registra una scelta sull'originale. None torna alla scelta automatica."""
        with self.lock:
            if self.work["state"] == "working":
                raise ValueError("riparazione in corso")
            holes = self.scene["views"][0]["holes"]
            if index not in range(len(holes)):
                raise ValueError("foro inesistente")
            hole = holes[index]
            hole["chosen"] = defect is not None
            hole["defect"] = hole["small"] if defect is None else bool(defect)
            self.save_choices()
            return {"defect": hole["defect"], "chosen": hole["chosen"]}

    def choose_zone(self, index: int, choice: str) -> dict:
        """Registra che cosa fare in una zona in cui due superfici si toccano a tratti."""
        with self.lock:
            if self.work["state"] == "working":
                raise ValueError("riparazione in corso")
            zones = self.scene["views"][0].get("zones", [])
            if index not in range(len(zones)) or choice not in CHOICES:
                raise ValueError("zona o scelta inesistente")
            zones[index]["choice"] = choice
            self.save_choices()
            return {"choice": choice}

    def save_choices(self) -> None:
        original = self.scene["views"][0]
        save_choices(self.folder.parent / self.scene["choices"], self.scene["size_mm"], original["holes"], original.get("zones", []))
        write_json(self.folder / "scene.json", self.scene)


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
        if url.path == "/status":
            return self.reply_json(self.server.work)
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
            if self.path == "/choose" and "zone" in body:
                return self.reply_json(self.server.choose_zone(body["zone"], body["choice"]))
            if self.path == "/choose":
                return self.reply_json(self.server.choose(body["hole"], body["defect"]))
        except (KeyError, TypeError, ValueError):
            return self.send_error(HTTPStatus.BAD_REQUEST)
        if self.path == "/apply":
            self.server.apply()
            return self.reply_json({})
        if self.path == "/done":
            self.reply_json({})
            # shutdown aspetta la fine del ciclo: da qui servirebbe un altro thread.
            threading.Thread(target=self.server.shutdown).start()
            return
        self.send_error(HTTPStatus.NOT_FOUND)


def open_review(folder: Path, rebuild: Callable[[Path], None]) -> None:
    """Apre la pagina e resta in attesa finché l'utente non ha finito."""
    with ReviewServer(Path(folder), rebuild) as server:
        url = f"http://{server.address}/"
        print(f"\nPagina di revisione: {url}\nSe il browser non si apre da solo, copia l'indirizzo. Per finire: «Ho finito» nella pagina, oppure Ctrl+C qui.", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    print(f"\nRevisione chiusa. Per riaprirla: python -m meshclean \"{folder}\"")
