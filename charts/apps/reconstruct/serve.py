"""THE APP'S NATIVE SIDE: one session of the core (the Python face, `nxr_neuro`) behind a small local HTTP server, for the steps a browser cannot run yet
(the released network's stored composition, the affine registration, the white and pial repair, the surface fit: no browser engine runs a network's
layers today, and they need more memory than a WebAssembly module has). It is a FACE: no maths, no logic of its own. It forwards session operations
(propose, resolve, apply), runs named pipelines, and serves objects' attributes and arrays (by region) so the page can draw them. The page chooses the
pipeline; this server only carries out the operations the page names.

    python serve.py --data <dataset folder> [--templates <folder of released packages> ...] [--package name@version#hash] [--container C ...] [--port 8765]

Routes (JSON unless stated):
    GET  /api/state                          the dataset folder, the containers it offers (its packages: today a subject's folder), the template folders,
                                             the package named at launch
    GET  /api/objects?container=C            the container's manifolds, fields, operators and selections, from their rows: id, class, name, properties,
                                             arrays (shape, dtype); no array is read
    GET  /api/object?id=I                    one object in play (stored or made), described the same way
    GET  /api/array?id=I&name=N[&start=a&stop=b]   the array's bytes (its own dtype, C order); headers X-Shape, X-Dtype
    POST /api/do         {operation, arguments}                         a session operation: propose, resolve, apply (the first applied, or the refusal),
                                                                         with the objects it made described
    POST /api/pipeline   {subject, pipeline, parameters, references}    a named pipeline run by the session on an open subject; its outputs described
    POST /api/surface    {name, positions, start, stop, faces, coordinate_system}   a MADE surface: the rows [start, stop) of the field `positions` (a region read) as the
                                                                         positions of the faces of the surface `faces` (object construction, nothing computed)
    POST /api/store      {id, name, subject}                            a made object stored in an open subject
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import nxr_neuro as nn
from nxr_neuro import operations

LOCK = threading.Lock()   # one session: its operations one at a time


class App:
    def __init__(self, data: Path, templates: list[Path], package: dict | None, subjects: list[str]):
        self.data, self.templates, self.package, self.subjects = data, templates, package, subjects
        self.session = nn.Session()
        self.dataset = nn.open_dataset(str(data))

    # ── descriptions: what the page needs to build an object of its own (attributes and array shapes; no values) ─────────────────────────────────────
    @staticmethod
    def describe(obj) -> dict:
        out = {"id": obj.id, "name": obj.name, "class": type(obj).__name__.lower()}
        try:
            out["properties"] = obj.properties()
        except Exception:   # an object with no properties of its own
            out["properties"] = {}
        arrays = []
        try:
            for name in obj.array_names():
                source = obj.array_source(name)
                arrays.append({"name": name, "shape": list(source["shape"]), "dtype": str(source["dtype"])})
        except Exception:
            pass
        out["arrays"] = arrays
        for relation in ("manifold", "from_manifold", "to_manifold"):
            related = getattr(obj, relation, None)
            if related is not None and hasattr(related, "id"):
                out[relation] = related.id
        return out

    def objects(self, subject: str) -> dict:
        s = self.session.subject(subject) if self._open(subject) else self.dataset.subject(subject)
        return {"manifolds": [self.describe(m) for m in s.manifolds()], "fields": [self.describe(f) for f in s.fields()],
                "operators": [self.describe(o) for o in s.operators()], "selections": [self.describe(x) for x in s.selections()]}

    def _open(self, subject: str) -> bool:
        try:
            return self.session.subject(subject) is not None
        except Exception:   # not open in the session
            return False

    def made_of(self, applied: dict) -> list[dict]:
        made = (applied.get("arguments") or {}).get("made") or {}
        out = []
        for role, ident in made.items():
            if not isinstance(ident, str):
                continue
            obj = self.session.object(ident)
            if obj is not None:
                out.append({"role": role, **self.describe(obj)})
        return out


class Handler(BaseHTTPRequestHandler):
    app: App

    def log_message(self, *args):   # quiet: the page shows each step's state and time
        pass

    def _json(self, status: int, body) -> None:
        data = json.dumps(body, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _fail(self, error: Exception) -> None:
        self._json(400, {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc(limit=3)})

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            with LOCK:
                if url.path == "/api/state":
                    return self._json(200, {"data": str(self.app.data), "containers": self.app.subjects or [s.name for s in self.app.dataset.subjects()],
                                            "templates": [str(t) for t in self.app.templates],
                                            "package": self.app.package})
                if url.path == "/api/objects":
                    return self._json(200, self.app.objects(q.get("container") or q["subject"]))
                if url.path == "/api/object":
                    obj = self.app.session.object(q["id"])
                    if obj is None:
                        raise KeyError(f"no object {q['id']} in play")
                    return self._json(200, self.app.describe(obj))
                if url.path == "/api/array":
                    obj = self.app.session.object(q["id"])
                    if obj is None:
                        raise KeyError(f"no object {q['id']} in play")
                    start, stop = (int(q["start"]), int(q["stop"])) if "start" in q else (None, None)
                    values = np.ascontiguousarray(obj.array(q["name"], start, stop))
                    data = values.tobytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("X-Shape", json.dumps(list(values.shape)))
                    self.send_header("X-Dtype", str(values.dtype))
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
            self._json(404, {"error": f"no route {url.path}"})
        except Exception as e:   # every refusal goes back to the page with its reason
            self._fail(e)

    def do_POST(self):
        url = urlparse(self.path)
        try:
            body = self._body()
            with LOCK:
                clock = time.perf_counter()
                if url.path == "/api/do":
                    applied = self.app.session.do(body["operation"], **(body.get("arguments") or {}))
                    out = {"applied": applied, "made": self.app.made_of(applied) if applied.get("result") == "applied" else []}
                elif url.path == "/api/pipeline":
                    subject = self.app.session.subject(body["subject"])
                    references = [self.app.session.subject(r) for r in body.get("references") or []]
                    outputs, computed, found = operations.run_pipeline(subject, body["pipeline"], body.get("parameters") or {}, references)
                    for obj in outputs.values():
                        self.app.session.put_made(obj) if self.app.session.object(obj.id) is None else None
                    out = {"outputs": {k: self.app.describe(v) for k, v in outputs.items()}, "computed": computed, "found": found}
                elif url.path == "/api/surface":
                    positions = self.app.session.object(body["positions"])
                    template = self.app.session.object(body["faces"])
                    rows = np.ascontiguousarray(positions.array("values", int(body["start"]), int(body["stop"])), np.float64).reshape(-1, 3)
                    faces = np.ascontiguousarray(template.array("faces"), np.int32)
                    made = nn.Manifold.surface(rows, faces, body["name"], coordinate_system=body.get("coordinate_system"))   # the frame the page states; none: none
                    self.app.session.put_made(made)
                    out = {"made": [self.app.describe(made)]}
                elif url.path == "/api/store":
                    obj = self.app.session.object(body["id"])
                    out = {"applied": self.app.session.store(obj, name=body["name"], subject=body["subject"])}
                else:
                    return self._json(404, {"error": f"no route {url.path}"})
                out["seconds"] = round(time.perf_counter() - clock, 3)
            self._json(200, out)
        except Exception as e:
            self._fail(e)


def main() -> None:
    parser = argparse.ArgumentParser(description="the app's native side: one session of the core behind a local HTTP server")
    parser.add_argument("--data", required=True, type=Path, help="the dataset folder")
    parser.add_argument("--templates", action="append", default=[], type=Path, help="a folder of released packages (repeatable)")
    parser.add_argument("--package", default="", help="a released model package the page may open by reference: name@version#content_hash")
    parser.add_argument("--container", action="append", default=[], help="a package of the dataset the page offers (repeatable; default: every one)")
    parser.add_argument("--port", type=int, default=8765)
    a = parser.parse_args()
    package = None
    if a.package:
        name, rest = a.package.split("@", 1)
        version, content_hash = rest.split("#", 1)
        package = {"name": name, "version": version, "content_hash": content_hash}
    Handler.app = App(a.data.resolve(), [t.resolve() for t in a.templates], package, a.container)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"nxr-neuro session server on http://127.0.0.1:{a.port} (dataset {a.data})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
