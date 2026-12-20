"""THE APP'S NATIVE SIDE: one session of the core (the Python face, `nxr_neuro`) behind a small local HTTP server, for the steps a browser cannot run yet
(the affine registration, the white and pial repair, the surface fit; the released network's stored composition when the page does not run it on its
own engine: the core then DESCRIBES it here and the page's TSL engine runs the description). It is a FACE: no maths, no logic of its own. It forwards session operations
(propose, resolve, apply), runs named pipelines, and serves objects' attributes and arrays (by region) so the page can draw them. The page chooses the
pipeline; this server only carries out the operations the page names.

    python serve.py [--data <dataset folder>] [--objects <folder of object files> ...] [--templates <folder of released packages> ...] [--package name@version#hash]
                    [--container C ...] [--port 8765]

A FOLDER OF OBJECT FILES (`--objects`, or POST /api/objectfolder) is a container like a package: its objects are listed from each file's zarr.json only
(`nxr_neuro.open_object_folder`: no array read), put in the session as made objects, and their arrays are served by region from the files when a view
asks. A field whose manifold is embedded in its file, or beside it in the folder, is listed on it; one whose manifold is neither is listed with `missing`
saying which object it names (its class, id and content hash), and no view opens it.

Routes (JSON unless stated):
    GET  /api/state                          the dataset folder, the containers it offers (its packages: today a subject's folder), the folders of object
                                             files (`files`: container names), the template folders, the package named at launch
    GET  /api/objects?container=C            the container's manifolds, fields, operators and selections, from their rows: id, class, name, properties,
                                             arrays (shape, dtype); no array is read
    GET  /api/object?id=I                    one object in play (stored or made), described the same way
    GET  /api/named?container=C&class=K&name=N   one object of an open container by its class (manifold, field, operator, selection) and name, described
                                             the same way (its row only: the container's other objects are not listed)
    GET  /api/array?id=I&name=N[&start=a&stop=b]   the array's bytes (its own dtype, C order); headers X-Shape, X-Dtype
    POST /api/do         {operation, arguments}                         a session operation: propose, resolve, apply (the first applied, or the refusal),
                                                                         with the objects it made described
    POST /api/pipeline   {subject, pipeline, parameters, references, store, missing}    a named pipeline run by the session on an open subject; its outputs described
    POST /api/surface    {name, positions, start, stop, faces, coordinate_system}   a MADE surface: the rows [start, stop) of the field `positions` (a region read) as the
                                                                         positions of the faces of the surface `faces` (object construction, nothing computed);
                                                                         its id derived from those arguments, so the same rows of the same field are the surface
                                                                         already in play
    POST /api/store      {id, name, subject}                            a made object stored in an open subject
    POST /api/objectfolder {path}                                       a folder of object files opened as a container (its name returned)
    POST /api/saveobject {id, path, embed, labels, replace}             an object in play saved to an object file (nxr_neuro.save_object); refused with
                                                                         the core's reason (e.g. an object whose rows are in a package's store only)
    POST /api/describe   {subject, composition, inputs, moving, transition, bindings, outputs}   A STORED COMPOSITION DESCRIBED BY THE CORE for an engine in the page: the
                                                                         definition read, the bindings made from the registration's transition (when `moving`
                                                                         and `transition` are given) and the run's own `bindings`, the composition made, checked
                                                                         (check_fits) and described (describe). Returns the document, a `key`, the arrays and
                                                                         input fields it names (id, dtype, shape); their values are kept here under the key.
                                                                         With `outputs` (the held outputs' roles), a transition and no `bindings`: `made`, the
                                                                         ids run_stored_composition gives those outputs (derived from the subject, composition,
                                                                         transition and input fields), for the page to bring its values back under
    GET  /api/described?key=K&id=I           the bytes of an array or input field of a description (float32 or int32, C order); headers X-Shape, X-Dtype
    POST /api/release    {key}                                          a description's values let go
    POST /api/fieldvalues?manifold=M&name=N&channels=C&value_type=T[&id=I]   (body: float32 bytes, C order)  a MADE field on the manifold M (in play) from values
                                                                         an engine in the page computed (object construction, nothing computed here); with `id`
                                                                         (a derived id, /api/describe's `made`) the field already in play under it, when there is one
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import nxr_neuro as nn
from nxr_neuro import compositions, operations

LOCK = threading.Lock()   # one session: its operations one at a time


class App:
    FILES = "files: "   # the container name of a folder of object files: FILES + its folder's name

    def __init__(self, data: Path | None, templates: list[Path], package: dict | None, subjects: list[str], object_folders: list[Path] = ()):
        self.data, self.templates, self.package, self.subjects = data, templates, package, subjects
        self.session = nn.Session()
        self.dataset = nn.open_dataset(str(data)) if data else None
        self.folders: dict = {}
        self.described: dict = {}   # a description's arrays and input fields by id, under its key (POST /api/describe), until released
        self.described_count = 0
        for folder in object_folders:
            self.add_folder(folder)

    def add_folder(self, folder: Path) -> str:
        name = self.FILES + folder.name
        k = 1
        while name in self.folders and Path(self.folders[name].folder).resolve() != folder.resolve():
            k += 1
            name = f"{self.FILES}{folder.name} ({k})"
        self.folders[name] = nn.open_object_folder(str(folder))   # the index: each file's zarr.json, no array
        return name

    def folder_objects(self, container: str) -> dict:
        """A folder's objects from the index's rows and each file's attributes: opened (nothing read), put in the session, described. An object that names
        a manifold neither embedded nor in the folder is listed from its index row with `missing`, and no view opens it."""
        folder = self.folders[container]
        out = {"manifolds": [], "fields": [], "operators": [], "selections": []}
        plural = {"manifold": "manifolds", "field": "fields", "operator": "operators", "selection": "selections"}
        seen: set = set()
        by_id = {r["id"]: r for r in folder.rows()}   # the index's files by id

        def add(obj, file, embedded=False):
            if obj.id in seen:
                return
            seen.add(obj.id)
            if self.session.object(obj.id) is None:
                self.session.put_made(obj)
            d = self.describe(obj)
            d["file"] = os.path.relpath(file, folder.folder) if file else None   # relative to the folder
            d["embedded"] = embedded
            out[plural[d["class"]]].append(d)

        for row in sorted(folder.rows(), key=lambda r: (r["class"] != "manifold", r["name"])):   # manifolds first: what a file names is listed before it
            try:
                obj = folder.open_object(row["id"])
            except Exception as e:   # it names an object that is not here
                refs = row.get("references") or {}
                named = "; ".join(f"{rel} {r.get('id', '')} ({r.get('content_hash', '')})" for rel, r in refs.items()) or str(e)
                props = {k: row[k] for k in ("kind", "value_type") if row.get(k)}
                first = next(iter(refs.values()), {})
                out[plural[row["class"]]].append({"id": row["id"], "name": row["name"], "class": row["class"], "properties": props, "arrays": [],
                                                  "file": os.path.relpath(row["path"], folder.folder), "embedded": False, "manifold": first.get("id"),
                                                  "missing": f"the object it names is not in this folder: {named}"})
                seen.add(row["id"])
                continue
            for relation in ("manifold", "from_manifold", "to_manifold"):   # what it names, embedded in its file or beside it, is listed with it
                related = getattr(obj, relation, None)
                if related is not None and hasattr(related, "id") and related.id not in seen:
                    other = by_id.get(related.id)
                    add(related, other["path"] if other else row["path"], embedded=other is None)
            add(obj, row["path"])
        return out

    # ── descriptions: what the page needs to build an object of its own (attributes and array shapes; no values) ─────────────────────────────────────
    @staticmethod
    def describe(obj) -> dict:
        cls = type(obj).__name__.lower()
        out = {"id": obj.id, "name": obj.name, "class": "selection" if cls == "storedselection" else cls}   # the class as the page names it (the Python class of a stored selection is StoredSelection)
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
        if subject in self.folders:
            return self.folder_objects(subject)
        s = self.session.subject(subject) if self._open(subject) else self.dataset.subject(subject)
        return {"manifolds": [self.describe(m) for m in s.manifolds()], "fields": [self.describe(f) for f in s.fields()],
                "operators": [self.describe(o) for o in s.operators()], "selections": [self.describe(x) for x in s.selections()]}

    def named(self, container: str, cls: str, name: str) -> dict:
        """one object of an open container by class and name, from its row"""
        if cls not in ("manifold", "field", "operator", "selection"):
            raise ValueError(f"no class {cls}: manifold, field, operator or selection")
        if not self._open(container):
            raise KeyError(f"{container} is not open in the session")
        subject = self.session.subject(container)
        return self.describe(getattr(subject, cls)(name))

    def _open(self, subject: str) -> bool:
        try:
            return self.session.subject(subject) is not None
        except Exception:   # not open in the session
            return False

    # ── a stored composition described for an engine in the page ─────────────────────────────────────────────────────────────────────────────────────
    def describe_stored(self, body: dict) -> dict:
        """the core reads the definition, makes the bindings, the composition, checks and describes it (run_stored_composition's steps, without executing); the
        description's arrays and input fields are kept under a key for the page to read by id"""
        package = self.session.subject(body["subject"])
        inputs = {}
        for name, ident in (body.get("inputs") or {}).items():
            field = self.session.object(ident)
            if field is None:
                raise KeyError(f"no field {ident} (input '{name}') in play")
            inputs[name] = field
        transition = None
        if body.get("moving") is not None and body.get("transition") is not None:
            transition = self.session.object(body["transition"])
            if transition is None:
                raise KeyError(f"no transition {body['transition']} in play")
        clock = time.perf_counter()
        document, arrays, read = compositions.describe_stored(package, body.get("composition") or "composition", inputs, body.get("moving"), transition, body.get("bindings"))
        described = time.perf_counter()
        values = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
        given = []
        for k, v in read.items():
            values[k] = np.ascontiguousarray(np.asarray(v).reshape(-1))
            given.append(k)
        for k, v in values.items():   # the dtypes the page's engine reads: float32, int32 (no copy when it is one already)
            values[k] = v.astype(np.int32, copy=False) if v.dtype.kind in "iu" else v.astype(np.float32, copy=False)
        timings = {"describe": round(described - clock, 3), "values": round(time.perf_counter() - described, 3)}
        self.described_count += 1
        key = f"description {self.described_count}"
        self.described[key] = values
        made = {}
        if body.get("outputs") and transition is not None and not body.get("bindings"):   # the ids the same run gives its held outputs natively (a derivation: no bindings of the page's own)
            made = self.session.propose("run_stored_composition", subject=body["subject"], composition=body.get("composition") or "composition", inputs=body.get("inputs") or {},
                                        moving=body["moving"], transition=body["transition"], outputs=list(body["outputs"]))["arguments"].get("made") or {}
        return {"key": key, "timings": timings, "description": document, "made": made, "arrays": [{"id": k, "dtype": str(v.dtype), "shape": list(v.shape)} for k, v in values.items() if k not in given],
                "inputs": [{"id": k, "dtype": str(values[k].dtype), "shape": list(values[k].shape)} for k in given]}

    def described_values(self, key: str, ident: str) -> np.ndarray:
        if key not in self.described:
            raise KeyError(f"no description {key} (released, or never made)")
        if ident not in self.described[key]:
            raise KeyError(f"the description {key} names no array or input field {ident}")
        return self.described[key][ident]

    def field_from_values(self, manifold: str, name: str, channels: int, value_type: str, data: bytes, ident: str = ""):
        """a MADE field on a manifold in play, from values an engine in the page computed; put in the session. `ident`: its derived id (the run's, /api/describe's
        `made`): the field already in play under it is returned (what was made from it is found, not made again)"""
        if ident and self.session.object(ident) is not None:
            return self.session.object(ident)
        where = self.session.object(manifold)
        if where is None:
            raise KeyError(f"no manifold {manifold} in play")
        values = np.frombuffer(data, np.float32)
        if channels < 1 or values.size % channels:
            raise ValueError(f"{values.size} values are not a whole number of rows of {channels} channels")
        made = nn.Field.made(where, np.ascontiguousarray(values.reshape(-1, channels) if channels > 1 else values), name, value_type, "", id=ident)
        self.session.put_made(made)
        return made

    def surface_from_rows(self, body: dict):
        """a MADE surface: the rows [start, stop) of the field `positions` on the faces of the surface `faces`, in the frame the page states (none: none); its id derived
        from those arguments, so the same rows of the same field give the surface already in play (and what was made from it is found)"""
        recipe = {"start": int(body["start"]), "stop": int(body["stop"]), "name": body["name"], "coordinate_system": body.get("coordinate_system")}
        ident = nn.made_id(nn.derivation_id("surface_from_rows", {"positions": [body["positions"]], "faces": [body["faces"]]}, json.dumps(recipe), "surface_from_rows 1"), "surface")
        if self.session.object(ident) is not None:
            return self.session.object(ident)
        positions = self.session.object(body["positions"])
        template = self.session.object(body["faces"])
        rows = np.ascontiguousarray(positions.array("values", recipe["start"], recipe["stop"]), np.float64).reshape(-1, 3)
        faces = np.ascontiguousarray(template.array("faces"), np.int32)
        made = nn.Manifold.surface(rows, faces, body["name"], coordinate_system=body.get("coordinate_system"), id=ident)
        self.session.put_made(made)
        return made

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
                    return self._json(200, {"data": str(self.app.data) if self.app.data else "",
                                            "containers": self.app.subjects or ([s.name for s in self.app.dataset.subjects()] if self.app.dataset else []),
                                            "files": list(self.app.folders), "templates": [str(t) for t in self.app.templates],
                                            "package": self.app.package})
                if url.path == "/api/objects":
                    return self._json(200, self.app.objects(q.get("container") or q["subject"]))
                if url.path == "/api/named":
                    return self._json(200, self.app.named(q["container"], q["class"], q["name"]))
                if url.path == "/api/object":
                    obj = self.app.session.object(q["id"])
                    if obj is None:
                        raise KeyError(f"no object {q['id']} in play")
                    return self._json(200, self.app.describe(obj))
                if url.path in ("/api/array", "/api/described"):
                    if url.path == "/api/described":
                        values = self.app.described_values(q["key"], q["id"])
                    else:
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
            if url.path == "/api/fieldvalues":   # the body is the values' bytes
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with LOCK:
                    made = self.app.field_from_values(q["manifold"], q["name"], int(q.get("channels", 1)), q.get("value_type", "scalar"), data, q.get("id", ""))
                    return self._json(200, {"made": [self.app.describe(made)]})
            body = self._body()
            with LOCK:
                clock = time.perf_counter()
                if url.path == "/api/do":
                    applied = self.app.session.do(body["operation"], **(body.get("arguments") or {}))
                    out = {"applied": applied, "made": self.app.made_of(applied) if applied.get("result") == "applied" else []}
                elif url.path == "/api/pipeline":
                    subject = self.app.session.subject(body["subject"])
                    references = [self.app.session.subject(r) for r in body.get("references") or []]
                    outputs, computed, found = operations.run_pipeline(subject, body["pipeline"], body.get("parameters") or {}, references, body.get("store"), self.app.session, body.get("missing") or "recompute")
                    for obj in outputs.values():
                        self.app.session.put_made(obj) if self.app.session.object(obj.id) is None else None
                    out = {"outputs": {k: self.app.describe(v) for k, v in outputs.items()}, "computed": computed, "found": found}
                elif url.path == "/api/surface":
                    made = self.app.surface_from_rows(body)
                    out = {"made": [self.app.describe(made)]}
                elif url.path == "/api/objectfolder":
                    path = Path(body["path"]).expanduser()
                    if not path.is_dir():
                        raise FileNotFoundError(f"no folder {path}")
                    out = {"container": self.app.add_folder(path)}
                elif url.path == "/api/saveobject":
                    obj = self.app.session.object(body["id"])
                    if obj is None:
                        raise KeyError(f"no object {body['id']} in play")
                    target = Path(body["path"]).expanduser()
                    target.parent.mkdir(parents=True, exist_ok=True)
                    attributes = nn.save_object(obj, str(target), embed=bool(body.get("embed", True)), labels=body.get("labels"),
                                                replace=bool(body.get("replace", False)))
                    out = {"saved": body["path"], "content_hash": attributes.get("content_hash"), "id": attributes.get("id")}
                elif url.path == "/api/describe":
                    out = self.app.describe_stored(body)
                elif url.path == "/api/release":
                    self.app.described.pop(body["key"], None)
                    out = {"released": body["key"]}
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
    parser.add_argument("--data", type=Path, default=None, help="the dataset folder (optional when --objects is given)")
    parser.add_argument("--objects", action="append", default=[], type=Path, help="a folder of object files, offered as a container (repeatable)")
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
    if not a.data and not a.objects:
        parser.error("give --data or --objects")
    Handler.app = App(a.data.resolve() if a.data else None, [t.resolve() for t in a.templates], package, a.container, [o.resolve() for o in a.objects])
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"nxr-neuro session server on http://127.0.0.1:{a.port} (dataset {a.data}; object folders {[str(o) for o in a.objects]})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
