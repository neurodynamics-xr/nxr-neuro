"""The bench's panels: ipywidgets over nxr-neuro's Python bindings. Nothing is computed here: every number shown is what nxr-neuro answered, and what it
does not answer yet is shown as "not available yet: <what>". Used by bench.ipynb beside it; not part of the nxr_neuro package.

The bench's small state (dataset, subject, the part picked, the pipeline, the open panel) is kept in <build>/bench/state.json (NXR_BUILD_DIR, else the
checkout's build/), outside the repository, and restored when the kernel restarts. Without NXR_BENCH_DATASET, a small synthetic dataset is made once
by nxr-neuro's own generator in <build>/bench/synthetic/."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import ipywidgets as w
from IPython.display import display

import nxr_neuro as nn
from nxr_neuro.compute import select as sel

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("NXR_BUILD_DIR", ROOT / "build")) / "bench"
STATE = HOME / "state.json"
CLASSES = ("manifolds", "fields", "selections", "operators", "statistics")
INSTANCES = {"manifolds": "manifold", "fields": "field", "selections": "selection", "operators": "operator"}   # the classes with an instance (nxr_neuro.Subject's methods)
PAGE = 200
TABS = ("1 Browse", "2 Pick a part", "3 Run", "4 Look", "5 Session")


def dataset_and_subject() -> tuple[str, str]:
    """NXR_BENCH_DATASET / NXR_BENCH_SUBJECT, else the synthetic dataset (made once: 8 channels, 200 Hz, 60 s, one bad span)"""
    given = os.environ.get("NXR_BENCH_DATASET")
    if given:
        subject = os.environ.get("NXR_BENCH_SUBJECT") or nn.list.subjects(dataset=given)["subjects"][0]["name"]
        return given, subject
    folder = HOME / "synthetic"
    if not (folder / "demo").exists():
        folder.mkdir(parents=True, exist_ok=True)
        nn._core._synthetic_dataset(str(folder), "demo", "S1", "rest", 8, 200.0, 60.0)
    return str(folder / "demo"), "S1"


def _pre(obj) -> w.HTML:
    text = obj if isinstance(obj, str) else json.dumps(obj, indent=1, default=str)
    return w.HTML(f"<pre style='font-size:11px;line-height:1.25;max-height:420px;overflow:auto;margin:0'>{html.escape(text)}</pre>")


def _gap(what: str) -> w.HTML:
    return w.HTML(f"<div style='color:#8a5a00'><b>not available yet:</b> {html.escape(what)}</div>")


def _table(rows: list[dict], columns: list[str]) -> w.HTML:
    head = "".join(f"<th style='text-align:left;padding:2px 8px'>{c}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td style='padding:2px 8px;vertical-align:top'>{html.escape(str(r.get(c, '')))}</td>" for c in columns) + "</tr>"
                   for r in rows)
    return w.HTML(f"<table style='font-size:12px;border-collapse:collapse'><tr>{head}</tr>{body}</table>")


def _shown(out: w.Output, *widgets) -> None:
    """replace what `out` shows; an error from nxr-neuro is shown as it came"""
    out.clear_output()
    with out:
        display(*widgets)


class Bench:
    """the five panels on one dataset and subject, in tabs; every change saved to the state file"""

    def __init__(self, dataset: str, subject: str):
        saved = json.loads(STATE.read_text()) if STATE.is_file() else {}
        self.state = saved if saved.get("dataset") == dataset else {}
        self.state.update(dataset=dataset)
        self.state.setdefault("subject", subject)
        self.dataset = dataset
        self.row: dict | None = None            # the node picked in Browse (its list row)
        self.tabs = w.Tab(children=[w.VBox() for _ in TABS])
        for i, title in enumerate(TABS):
            self.tabs.set_title(i, title)
        self.tabs.observe(lambda c: self.save(tab=c["new"]), "selected_index")
        self.tabs.children = [self.browse(), self.pick(), self.run(), self.look(), self.session()]
        self.tabs.selected_index = self.state.get("tab", 0)

    def save(self, **changes) -> None:
        self.state.update(changes)
        HOME.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(self.state, indent=1))

    @property
    def subject(self) -> str:
        return self.state["subject"]

    def _try(self, out: w.Output, call):
        try:
            return call()
        except Exception as error:   # nxr-neuro's refusal, shown with its reason
            _shown(out, w.HTML(f"<pre style='color:#a00'>{html.escape(type(error).__name__ + ': ' + str(error))}</pre>"))
            return None

    # ---- 1. Browse: dataset -> subjects -> nodes of the four classes, as instances of their classes (a list row where nxr-neuro has no class yet) ----
    def browse(self) -> w.Widget:
        shown = nn.show.dataset(dataset=self.dataset)
        schema = nn.show.types()["schema"]
        names = [s["name"] for s in nn.list.subjects(dataset=self.dataset)["subjects"]]
        subject = w.Dropdown(options=names, value=self.subject if self.subject in names else names[0], description="subject")
        cls = w.ToggleButtons(options=CLASSES, value=self.state.get("class", "fields"))
        nodes = w.Select(rows=18, layout=w.Layout(width="440px"))
        more = w.Button(description="next page", disabled=True)
        detail = w.Output(layout=w.Layout(width="100%"))
        rows: list[dict] = []
        page = {"next": None}
        dataset = nn.open_dataset(self.dataset)   # the classes, read only
        trail: list = []                           # the instances reached in this panel, held, so reaching one again shows it is the same object

        def load(_=None, after=None):
            nonlocal rows
            r = self._try(detail, lambda: getattr(nn.list, cls.value)(dataset=self.dataset, subject=subject.value, limit=PAGE, after=after))
            if r is None:
                return
            rows = (rows if after else []) + r["rows"]
            page["next"] = r.get("next")
            more.disabled = not page["next"]
            nodes.options = [(f"{x['name']}   ({x.get('kind', '')})", i) for i, x in enumerate(rows)]
            want = self.state.get("node")
            nodes.value = next((i for i, x in enumerate(rows) if x["name"] == want), None)
            changed = subject.value != self.subject
            self.save(subject=subject.value, **{"class": cls.value})
            if changed:     # the other panels read the subject when made
                self.row = None
                self.tabs.children = (self.tabs.children[0], self.pick(), self.run(), self.look(), self.session())

        def chosen(_=None):
            if nodes.value is None:
                return
            row = self.row = dict(rows[nodes.value], **{"class": cls.value})
            self.save(node=row["name"])
            if cls.value in INSTANCES:   # the node as an instance of its class (nxr_neuro.Manifold, Field, Selection, Operator)
                made = self._try(detail, lambda: getattr(dataset.subject(subject.value), INSTANCES[cls.value])(row["id"]))
                if made is not None:
                    self._instance(detail, made, trail, f"{subject.value} / {cls.value}")
                return
            # a class nxr-neuro has no instance of yet: the list row
            t = row.get("type") or {}
            factors = (t.get("domain") or {}).get("factors") or ([t] if "n" in t else [])
            check = self._schema_check(schema, t)
            sizes = [dict(factor=f.get("label"), kind=f.get("kind"), n=f.get("n"), space=(f.get("coordinate_system") or {}).get("space")) for f in factors]
            lineage = {k: v for k, v in (row.get("lineage") or {}).items() if v}
            _shown(detail, _gap(f"a class for {cls.value} (the list row is shown)"),
                   w.HTML(f"<b>{html.escape(row['name'])}</b> &nbsp; id <code>{row['id']}</code> &nbsp; kind <i>{html.escape(str(row.get('kind')))}</i>"),
                   w.HTML(f"<code>{html.escape(t.get('text', ''))}</code>"), check,
                   _table(sizes, ["factor", "kind", "n", "space"]) if sizes else _gap("sizes of this node in its list row"),
                   w.HTML("<b>relations</b> (lies on, made from)"), _pre(lineage or "none recorded"),
                   w.Accordion(children=[_pre(row)], titles=("the whole row",)))

        subject.observe(load, "value")
        cls.observe(load, "value")
        nodes.observe(chosen, "value")
        more.on_click(lambda _: load(after=page["next"]))
        load()
        chosen()
        top = {k: shown[k] for k in ("dataset", "form", "schema_version", "subjects", "kinds") if k in shown}   # a catalogue or one package
        head = _table([dict(top, **shown.get("nodes", {}))], [*top, *shown.get("nodes", {})])
        props = dataset.properties()
        about = w.HTML(f"<b>nxr_neuro.Dataset</b> {html.escape(repr(dataset))}: " + html.escape(", ".join(f"{k} {v}" for k, v in props.items() if v is not None)))
        return w.VBox([head, about, subject, cls, w.HBox([w.VBox([nodes, more]), detail])])

    def _instance(self, out: w.Output, obj, trail: list, reached: str) -> None:
        """one instance: its properties, its relations (a button opens the related instance), how it was made, and whether it is an instance already reached"""
        same = next((path for held, path in trail if held is obj), None)
        if same is None:
            trail.append((obj, reached))
        cls = type(obj).__name__
        rel = obj.relations() if hasattr(obj, "relations") else {}
        made = getattr(obj, "made_by", None)

        def opener(target, label):
            b = w.Button(description=f"{type(target).__name__} {target.name}", tooltip=label, layout=w.Layout(width="auto"))
            b.on_click(lambda _: self._instance(out, target, trail, f"{reached} -> {label}"))
            return b

        rows = []
        for name, value in rel.items():
            if value is None:
                rows.append(w.HTML(f"<code>{name}</code>: none"))
            elif isinstance(value, dict):
                rows.append(w.HBox([w.HTML(f"<code>{name}</code>: a row (no class)&nbsp;"), _pre(value)]))
            else:
                twin = next((n for n, v in rel.items() if n != name and v is value), None)   # two relations holding ONE instance
                note = f"&nbsp;<span style='background:#dfd;padding:1px 6px'>the same instance as <code>{twin}</code></span>" if twin else ""
                rows.append(w.HBox([w.HTML(f"<code>{name}</code>:&nbsp;"), opener(value, name), w.HTML(note)]))
        if made:
            factors = [opener(f, f"factor {i}") for i, f in enumerate(made["of"])]
            levels = f" levels {made['levels']}" if "levels" in made else ""
            how = w.HBox([w.HTML(f"<b>made_by</b>: {made['operation']} of&nbsp;"), *factors, w.HTML(levels)])
        else:
            how = w.HTML("<b>made_by</b>: none (stored as it is)" if hasattr(obj, "made_by") else "")
        badge = (f"<span style='background:#dfd;padding:1px 6px'>the same instance as reached by {html.escape(same)} (object {id(obj):#x})</span>"
                 if same else f"<span style='color:#666'>object {id(obj):#x}</span>")
        props = obj.properties()
        _shown(out, w.HTML(f"<b>nxr_neuro.{cls}</b> <b>{html.escape(obj.name)}</b> &nbsp; id <code>{obj.id}</code> &nbsp; {badge}<br>"
                           f"<span style='color:#666'>reached by {html.escape(reached)}</span>"),
               how, w.HTML("<b>relations</b> (a button opens the related instance)"), *rows,
               w.HTML("<b>properties</b>"),
               _table([dict(property=k, value=json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in props.items()], ["property", "value"]))

    @staticmethod
    def _schema_check(schema: dict, type_: dict) -> w.HTML:
        try:
            import jsonschema
        except ImportError:
            return _gap("the schema check (jsonschema is not in this environment)")
        try:
            jsonschema.validate(type_, schema)
            return w.HTML(f"<span style='color:#060'>type valid against nxr-neuro's type schema {schema.get('version')}</span>")
        except jsonschema.ValidationError as error:
            return w.HTML(f"<span style='color:#a00'>type NOT valid against the schema: {html.escape(error.message[:300])}</span>")

    # ---- 2. Pick a part: what a read would take ----
    def pick(self) -> w.Widget:
        start = w.FloatText(value=self.state.get("from", 0.0), description="from (s)")
        stop = w.FloatText(value=self.state.get("to", 10.0), description="to (s)")
        whole = w.Checkbox(value=self.state.get("all", False), description="whole recording")
        level = w.IntSlider(value=self.state.get("level", 9), min=0, max=24, description="time level k")
        lo = w.FloatText(value=self.state.get("band", [8.0, 12.0])[0], description="band lo (Hz)")
        hi = w.FloatText(value=self.state.get("band", [8.0, 12.0])[1], description="band hi (Hz)")
        go = w.Button(description="what would be read", button_style="primary")
        out = w.Output()

        def show(_=None):
            self.save(**{"from": start.value, "to": stop.value, "all": whole.value, "level": level.value, "band": [lo.value, hi.value]})
            row = self.row
            if row is None:
                return _shown(out, w.HTML("pick a node in Browse first"))
            if row["class"] != "fields":
                return _shown(out, w.HTML(f"<b>{html.escape(row['name'])}</b> ({row['class']})"),
                              _gap(f"read {row['class'][:-1]} --shape-only (only a time-resolved field answers what a read takes)"))
            span = dict(all=True) if whole.value else dict(from_=start.value, to=stop.value)
            r = self._try(out, lambda: nn.read.field(dataset=self.dataset, subject=self.subject, name=row["name"], shape_only=True, **span))
            if r is None:
                return
            t = row["type"]
            time = next(f for f in t["domain"]["factors"] if (f.get("coordinate_system") or {}).get("space") == "time")
            line = self._try(out, lambda: sel.lineLevel(time["n"], t["sfreq"], level.value))
            band = self._try(out, lambda: sel.timeLevelOfBand(lo.value, hi.value, t["sfreq"]))
            if line is None or band is None:
                return
            read = {k: r.get(k) for k in ("manifold", "n_channels", "dtype", "rate", "n_samples", "projectors", "reading")}
            _shown(out, w.HTML(f"<b>{html.escape(row['name'])}</b>: the read of {html.escape(str(r['span'].get('chunks')))}"),
                   _table([dict(read, rows=len(r.get("rows") or []))], [*read, "rows"]),
                   w.HTML("<b>the span and its chunks</b>"), _pre(json.dumps(r["span"])), _gap("the bytes a read takes (read field --shape-only gives rows, samples and dtype)"),
                   w.HTML(f"<b>time levels</b> (nxr_neuro.compute.select.lineLevel): level {line.level}: {line.cells} cells over {line.samples} samples at "
                          f"{line.rate} Hz; the band [{lo.value}, {hi.value}] Hz sets level <b>{band}</b> (timeLevelOfBand)"),
                   _gap("the joint grid of a stored field from its rows (compute.select.joint takes codes and radices, not a stored node)"))

        for x in (start, stop, whole, level, lo, hi):
            x.observe(lambda _: self.save(**{"from": start.value, "to": stop.value, "all": whole.value, "level": level.value, "band": [lo.value, hi.value]}),
                      "value")
        go.on_click(show)
        return w.VBox([w.HTML("The part: the node picked in Browse, a time span of it, a time level, a band."),
                       w.HBox([start, stop, whole]), level, w.HBox([lo, hi]), go, out])

    # ---- 3. Run: a pipeline, its compiled typed graph, its plan, then run on the part ----
    def run(self) -> w.Widget:
        pipelines = {p.name: p for p in nn.list.pipelines() if p.scope != "group"}
        choice = w.Dropdown(options=sorted(pipelines), value=self.state.get("pipeline", "psd") if self.state.get("pipeline", "psd") in pipelines else None,
                            description="pipeline")
        params = w.Textarea(value=self.state.get("parameters", ""), placeholder="one NAME=VALUE a line (VALUE read as JSON, else text)",
                            layout=w.Layout(width="520px", height="70px"))
        compile_, dry, run = w.Button(description="compile"), w.Button(description="plan (dry run)"), w.Button(description="run on the part", button_style="warning")
        helptext, out, progress = w.Output(), w.Output(), w.Output(layout=w.Layout(max_height="160px", overflow="auto"))

        def parsed() -> dict:
            pairs = [line.split("=", 1) for line in params.value.splitlines() if "=" in line]
            values = {}
            for k, v in pairs:
                try:
                    values[k.strip()] = json.loads(v)
                except ValueError:
                    values[k.strip()] = v.strip()
            return values

        def describe(_=None):
            p = pipelines.get(choice.value)
            if p is None:
                return
            if not params.value and any(x["name"] == "recording" for x in p.parameters) and self.row and self.row.get("kind") == "recording":
                params.value = f"recording={self.row['name']}"
            self.save(pipeline=choice.value)
            _shown(helptext, _pre(p.help()))

        def compiled(_=None):
            self.save(parameters=params.value)
            c = self._try(out, lambda: nn.compile(choice.value, dataset=self.dataset, subject=self.subject, set=[f"{k}={json.dumps(v)}" for k, v in parsed().items()]))
            if c is None:
                return
            shown = []
            for plan in c["plans"]:
                g = plan["graph"]
                values = g.get("values") or {}
                nodes = [dict(section=n["section"], node=n["node"], kind=n["kind"], time=n.get("time"), inputs=", ".join(n.get("in", {}).values()),
                              outputs="; ".join(f"{v}: {values.get(v, {}).get('text', '?')}" for v in n.get("out", {}).values())) for n in g["nodes"]]
                bound = [dict(input=b["input"], name=b["name"], cls=b["class"], kind=b.get("kind"), id=b["id"]) for b in plan.get("bind", []) + plan.get("streams", [])]
                shown += [w.HTML(f"<b>{html.escape(g['name'])}</b> on <i>{html.escape(str(plan.get('anchor')))}</i>: overlap {g.get('halo')} samples, aligned to {g.get('align')}"),
                          w.HTML("<b>the inputs, bound to stored rows</b>"), _table(bound, ["input", "name", "cls", "kind", "id"]),
                          w.HTML("<b>the compiled graph</b> (each value's type checked)"), _table(nodes, ["section", "node", "kind", "time", "inputs", "outputs"]),
                          w.HTML("<b>outputs</b>"), _table([dict(name=o["name"], type=o["type"].get("text")) for o in g["outputs"]], ["name", "type"])]
            _shown(out, *shown, w.Accordion(children=[_pre(c)], titles=("the whole compile result",)))

        def span() -> dict:
            return dict(all=True) if self.state.get("all") else dict(from_=self.state.get("from", 0.0), to=self.state.get("to", 10.0))

        def planned(_=None):
            self.save(parameters=params.value)
            r = self._try(out, lambda: nn.run(choice.value, self.dataset, self.subject, dry_run=True, **span(), **parsed()))
            if r is not None:
                _shown(out, *[_pre(x.get("info", {}).get("plan") or x) for x in r["runs"]])

        def ran(_=None):
            self.save(parameters=params.value)
            progress.clear_output()
            say = lambda line: progress.append_stdout(json.dumps(line, default=str)[:200] + "\n")   # noqa: E731
            r = self._try(out, lambda: nn.run(choice.value, self.dataset, self.subject, progress=say, **span(), **parsed()))
            if r is None:
                return
            made = []
            for s in r["stored"]:      # what it made: each stored name's row, with its type
                found = [(c, x) for c in CLASSES for x in getattr(nn.list, c)(dataset=self.dataset, subject=self.subject, name=s["name"])["rows"]
                         if x["id"] == s.get("id")]
                c, x = found[0] if found else ("?", {})
                made.append(dict(output=s.get("output"), name=s["name"], cls=c, id=s.get("id"), type=(x.get("type") or {}).get("text", "")))
            _shown(out, w.HTML(f"<b>{html.escape(r['pipeline'])}</b>: cache <i>{r['cache']}</i>, {r.get('seconds', 0):.3f} s, "
                               f"time range {json.dumps(span())}"),
                   _table(made, ["output", "name", "cls", "id", "type"]) if made else w.HTML("nothing stored"),
                   w.Accordion(children=[_pre(r)], titles=("the whole run result",)))

        choice.observe(describe, "value")
        compile_.on_click(compiled)
        dry.on_click(planned)
        run.on_click(ran)
        describe()
        return w.VBox([w.HTML("Runs on the subject over the time span picked in panel 2."), choice, helptext, params, w.HBox([compile_, dry, run]), progress, out])

    # ---- 4. Look: a surface (and a field, a labelling on it) in the hosted Studio Stage; nxr only here ----
    def look(self) -> w.Widget:
        try:
            from nxr.io import open as open_subject
            from nxr.show.notebook import studio_host
        except ImportError as error:
            return _gap(f"viewing needs nxr (nxr.show.notebook.studio_host), not importable here: {error}")
        surfaces = [x["name"] for x in nn.list.manifolds(dataset=self.dataset, subject=self.subject, kind="surface")["rows"]]
        if not surfaces:
            return _gap("a surface in this subject to look at (the synthetic dataset has none)")
        surface = w.Dropdown(options=surfaces, value=self.state.get("surface") if self.state.get("surface") in surfaces else surfaces[0], description="surface")
        field, labelling = w.Dropdown(description="field"), w.Dropdown(description="labelling")
        go, out, address = w.Button(description="look", button_style="primary"), w.Output(), w.HTML()

        def on(_=None):
            fields = nn.list.fields(dataset=self.dataset, subject=self.subject, on=surface.value, limit=PAGE)["rows"]
            sets = nn.list.selections(dataset=self.dataset, subject=self.subject, on=surface.value, kind="set", limit=PAGE)["rows"]
            field.options = [("none", None)] + [(x["name"], x["name"]) for x in fields]
            labelling.options = [("none", None)] + [(x["name"], x["name"]) for x in sets]
            self.save(surface=surface.value)

        def looked(_=None):
            def made():
                subject = open_subject(self.dataset, self.subject)
                return studio_host(subject.manifold(surface.value), subject.field(field.value) if field.value else None,
                                   subject.selection(labelling.value) if labelling.value else None)
            host = self._try(out, made)
            if host is None:
                return
            host.observe(lambda c: setattr(address, "value", f"addressed: <code>{html.escape(json.dumps(c['new']))}</code>"), "address")
            _shown(out, host)

        surface.observe(on, "value")
        go.on_click(looked)
        on()
        return w.VBox([w.HTML("Drawn by the Studio's own runtime and Stage (nxr's host widget); a click comes back as the address."),
                       surface, field, labelling, go, address, out])

    # ---- 5. Session: a placeholder until the session layer exists ----
    def session(self) -> w.Widget:
        handle = nn.open(self.dataset)
        bound = sorted(k for k, v in vars(handle).items() if not k.startswith("_") and not isinstance(v, str) and not callable(v))
        return w.VBox([w.HTML("<b>The session arrives with the session layer</b> (the identity map, the selections in play, the address, the clock, "
                              "the operation log). Meanwhile, what the dataset handle <code>nxr_neuro.open(dataset)</code> holds:"),
                       _table([dict(handle=repr(handle), mode=handle.mode, closed=handle.closed)], ["handle", "mode", "closed"]),
                       w.HTML("<b>its verbs, with the dataset bound</b>"),
                       _table([dict(verb=v, nouns=", ".join(n for n in vars(getattr(handle, v)) if not n.startswith("_"))) for v in bound],
                              ["verb", "nouns"])])

    def show(self) -> None:
        display(w.HTML(f"<b>nxr-neuro {nn.__version__}</b> from <code>{html.escape(os.path.dirname(nn.__file__))}</code> &nbsp; "
                       f"dataset <code>{html.escape(self.dataset)}</code>, subject <b>{html.escape(self.subject)}</b> &nbsp; state <code>{STATE}</code>"),
                self.tabs)
