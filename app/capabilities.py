"""Capabilities: results read at request time from files under runs/, as app/results_manifest.json directs.

Every value carries its interval, its seed count and where it came from (file and key path),
so the page can show provenance beside it, and one or two sentences filled from those values
(app.explain): what the value is, what it is compared with, whether the interval excludes
the comparison, and n. A source that is missing, unreadable or lacking a key gives
"not measured" in place of the value. A source outside runs/, or a JSON file whose header
declares the test tier, is refused before it is read (app.repo.declares_test_tier). A pending
card is shown only while no entry carries its claim.

Sources are JSON by default. `"format": "last_json_line"` reads the last non-empty line of a
text file as JSON, which is how the line-B scorer ends its report; a class-entropy printout
is read line by line with the regular expressions its manifest entry gives. A training report
that such a printout names is read only as far as its header (app.repo.read_header), for the
preregistration it belongs to.

Every string an entry returns is screened: one that words a claim the owner has not licensed
(FORBIDDEN) is replaced by NOT_SHOWN, whichever file it came from.
"""

import json
import re
from pathlib import Path

from app import explain
from app.repo import declares_test_tier, inside, read_header

MANIFEST = Path(__file__).with_name("results_manifest.json")
NOT_MEASURED = "not measured"
NOT_SHOWN = "not shown: this wording is outside what the preregistration licenses"
FORBIDDEN = (  # lower-case fragments of claims no page may show
    "does not matter", "doesn't matter", "do not matter", "not matter", "suffice", "treatment cost", "trend", "promising",
    "directionally", "no better", "is irrelevant",
)  # fmt: skip


class SourceError(Exception):
    """A source file the page cannot use; the message says why."""


def key_text(path: list) -> str:
    return " › ".join(str(part) for part in path)


def dig(data, path: list):
    for part in path:
        if not isinstance(data, dict) or part not in data:
            raise SourceError(f"key {key_text(path)} is absent")
        data = data[part]
    return data


def number(value, path: list) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SourceError(f"{key_text(path)} is not a number")
    return float(value)


def pair(value, path: list) -> list[float]:
    if not isinstance(value, list) or len(value) != 2:
        raise SourceError(f"{key_text(path)} is not a pair of bounds")
    return [number(v, path) for v in value]


class Sources:
    """Reads and caches the run files one request needs, refusing any outside runs/ or of the test tier."""

    def __init__(self, root: Path):
        self.root = root
        self._data: dict[tuple[str, str], object] = {}

    def path(self, relative: str) -> Path:
        path = self.root / relative
        if not inside(self.root / "runs", path):
            raise SourceError(f"{relative} is not under runs/")
        if not path.is_file() or path.stat().st_size == 0:
            raise SourceError(NOT_MEASURED)
        if declares_test_tier(path):
            raise SourceError("refused: the file declares the test tier")
        return path

    def load(self, relative: str, form: str = "json"):
        if (relative, form) not in self._data:
            path = self.path(relative)
            try:
                text = path.read_text(encoding="utf-8")
                if form == "json":
                    value = json.loads(text)
                elif form == "last_json_line":
                    lines = [line for line in text.splitlines() if line.strip()]
                    value = json.loads(lines[-1])
                elif form == "text":
                    value = text.splitlines()
                else:
                    raise SourceError(f"unknown source format {form!r}")
            except (OSError, ValueError, IndexError) as exc:
                raise SourceError(f"unreadable: {exc}") from exc
            self._data[(relative, form)] = value
        return self._data[(relative, form)]

    def header(self, relative: str) -> dict:
        """Only the header of a run file: its tier, preregistration and launch id; never a value."""
        path = self.root / relative
        if not inside(self.root / "runs", path) or not path.is_file():
            raise SourceError(f"{relative} is not a run file on this machine")
        return read_header(path)


def measured(value: float, lo: float, hi: float, level: float, method: str, source: str, key: list, interval_source: str, interval_key: list) -> dict:
    return {"value": value, "lo": lo, "hi": hi, "level": level, "method": method,
            "provenance": {"source": source, "key": key_text(key), "interval_source": interval_source, "interval_key": key_text(interval_key)}}  # fmt: skip


def read_measure(node, spec: dict, sources: Sources, source: str, prefix: list) -> dict:
    """A value and its interval: a half-width key beside the value, or explicit bounds, possibly from another file."""
    value_key, interval = spec["value"], spec["interval"]
    value = number(dig(node, value_key), prefix + value_key)
    interval_source = interval.get("source", source)
    holder = sources.load(interval_source) if "source" in interval else node
    interval_prefix = [] if "source" in interval else prefix
    if "half_width" in interval:
        half = number(dig(holder, interval["half_width"]), interval_prefix + interval["half_width"])
        lo, hi, interval_key = value - half, value + half, interval_prefix + interval["half_width"]
    else:
        lo, hi = pair(dig(holder, interval["bounds"]), interval["bounds"])
        interval_key = interval_prefix + interval["bounds"]
    level = number(dig(holder, interval["level_key"]), interval["level_key"]) if "level_key" in interval else interval["level"]
    return measured(value, lo, hi, level, interval["method"], source, prefix + value_key, interval_source, interval_key)


def seed_count(spec: dict, data, sources: Sources, source: str) -> dict:
    origin = spec.get("source", source)
    holder = sources.load(origin) if "source" in spec else data
    if "length_of" in spec:
        values = dig(holder, spec["length_of"])
        if not isinstance(values, list):
            raise SourceError(f"{key_text(spec['length_of'])} is not a list")
        return {"value": len(values), "unit": spec["unit"], "source": origin, "key": f"length of {key_text(spec['length_of'])}"}
    return {"value": int(number(dig(holder, spec["key"]), spec["key"])), "unit": spec.get("unit", ""), "source": origin, "key": key_text(spec["key"])}


def row_label(entry: dict, name: str) -> str:
    if name in entry.get("row_labels", {}):
        return entry["row_labels"][name]
    for prefix, label in entry.get("row_label_prefixes", {}).items():
        if name.startswith(prefix):
            return label + " " + name.removeprefix(prefix)
    return entry["row_label_template"].format(name=name) if "row_label_template" in entry else name


# ---------------------------------------------------------------------------- explanations of the generic charts


def explain_rows(entry: dict, out: dict) -> None:
    """A sentence under every row, and the card's versus line, against the row the manifest names as the baseline."""
    n, unit = out["n"]["value"], out["n"]["unit"]
    versus = entry.get("versus", {})
    base = next((r for r in out["rows"] if r["name"] == versus.get("row")), None)
    for row in out["rows"]:
        text = explain.value_sentence(row["label"], row["value"], row["lo"], row["hi"], row["level"], n, unit)
        if base is not None and row is not base:
            text += " " + explain.versus_sentence(base["label"], row["value"], row["lo"], row["hi"], base["value"], base["lo"], base["hi"])
        row["sentence"] = text
    focus = next((r for r in out["rows"] if r["name"] == entry.get("focus", entry.get("headline"))), None)
    if focus is None or base is None:
        out["versus"] = explain.NOT_MEASURED if base is None else focus_free_versus(out["rows"], base)
    else:
        out["versus"] = (f"{focus['label']}: {explain.num(focus['value'])}. "
                         + explain.versus_sentence(base["label"], focus["value"], focus["lo"], focus["hi"], base["value"], base["lo"], base["hi"]))
    out["finding"] = rows_finding(entry, out["rows"])


def focus_free_versus(rows: list[dict], base: dict) -> str:
    """With no focus row: how many rows sit below the baseline and how many of those have intervals clear of it."""
    others = [r for r in rows if r is not base]
    below = [r for r in others if r["value"] < base["value"]]
    clear = [r for r in below if r["hi"] < base["lo"]]
    return (f"Versus {base['label']} ({explain.num(base['value'])}): {len(below)} of {len(others)} rows are below it, and "
            f"{len(clear)} of those have intervals that do not overlap it.")


def rows_finding(entry: dict, rows: list[dict]) -> str:
    if not rows:
        return explain.NOT_MEASURED
    low = min(rows, key=lambda r: r["value"])
    return f"{low['label']} is lowest, {explain.num(low['value'])} {entry.get('axis_label', '').lower()}".rstrip()


def explain_lines(entry: dict, out: dict) -> None:
    n, unit = out["n"]["value"], out["n"]["unit"]
    versus = entry.get("versus", {})
    base = next((s for s in out["series"] if s["name"] == versus.get("series")), None)
    for series in out["series"]:
        for i, point in enumerate(series["points"]):
            text = explain.value_sentence(f"{series['label']} at σ = {point['x']:g}", point["value"], point["lo"], point["hi"], point["level"], n, unit)
            if base is not None and series is not base:
                b = base["points"][i]
                text += " " + explain.versus_sentence(base["label"], point["value"], point["lo"], point["hi"], b["value"], b["lo"], b["hi"])
            point["sentence"] = text
    focus = next((s for s in out["series"] if s["name"] == entry.get("focus")), None)
    if focus is None or base is None:
        out["versus"] = explain.NOT_MEASURED
    else:
        pairs = list(zip(focus["points"], base["points"]))
        below = sum(p["value"] < b["value"] for p, b in pairs)
        separated = sum(p["hi"] < b["lo"] or p["lo"] > b["hi"] for p, b in pairs)
        out["versus"] = explain.series_versus_sentence(focus["label"], base["label"], below, separated, len(pairs))
    if focus is not None:
        last = focus["points"][-1]
        out["finding"] = f"{focus['label']} reaches {explain.num(last['value'])} at σ = {last['x']:g}"
    else:
        out["finding"] = explain.NOT_MEASURED


def explain_fields(entry: dict, out: dict) -> None:
    n, unit = out["n"]["value"], out["n"]["unit"]
    fields = {f["name"]: f for f in out["fields"]}
    for f in out["fields"]:
        f["sentence"] = explain.value_sentence(f["label"], f["value"], f["lo"], f["hi"], f["level"], n, unit, digits=4)
    lines = []
    for spec in entry.get("versus", []):
        f = fields.get(spec["field"])
        if f is None:
            continue
        if "constant" in spec and "margin" in out:
            text = explain.versus_margin_sentence(spec["label"], f["lo"], f["hi"], spec["constant"], out["margin"]["value"], f["level"])
        elif "constant" in spec:
            text = explain.versus_constant_sentence(spec["label"], f["value"], f["lo"], f["hi"], spec["constant"], f["level"])
        else:
            other = fields[spec["against"]]
            text = explain.versus_sentence(other["label"].split(",")[0], f["value"], f["lo"], f["hi"], other["value"], other["lo"], other["hi"])
        f["sentence"] += " " + text
        lines.append(f"{f['name']}: {text}")
    out["versus"] = " ".join(lines) if lines else explain.NOT_MEASURED
    head = fields.get(entry.get("headline"))
    out["finding"] = f"{head['label'].split(' (')[0]} = {explain.num(head['value'], 3)}" if head else explain.NOT_MEASURED


# ---------------------------------------------------------------------------- Claim B: the line-B equivalence test


def read_difference(node: dict, path: list) -> dict:
    out = {"mean": number(dig(node, ["mean"]), path + ["mean"]), "ci95": pair(dig(node, ["ci95"]), path + ["ci95"]),
           "iqm": number(dig(node, ["iqm"]), path + ["iqm"]), "n": int(number(dig(node, ["n"]), path + ["n"])),
           "keys": {"mean": key_text(path + ["mean"]), "ci95": key_text(path + ["ci95"])}}  # fmt: skip
    if "ci90" in node:
        out["ci90"] = pair(node["ci90"], path + ["ci90"])
        out["keys"]["ci90"] = key_text(path + ["ci90"])
    for name in ("probability_oc_sac_fails_less", "seeds_oc_sac_lower"):
        if name in node:
            out[name] = number(node[name], path + [name])
    if isinstance(node.get("sign_flip"), dict) and "p" in node["sign_flip"]:
        out["sign_flip_p"] = number(node["sign_flip"]["p"], path + ["sign_flip", "p"])
    return out


def read_equivalence(entry: dict, data: dict, sources: Sources, out: dict) -> None:
    source = entry["source"]
    margin = number(dig(data, entry["margin"]), entry["margin"])
    out["margin"] = {"value": margin, "source": source, "key": key_text(entry["margin"])}
    out["verdict"] = {"text": str(dig(data, entry["verdict"])), "source": source, "key": key_text(entry["verdict"])}
    out["sentence"] = {"text": str(dig(data, entry["sentence"])), "source": source, "key": key_text(entry["sentence"])}
    flags = dig(data, entry["flags"])
    if not isinstance(flags, list):
        raise SourceError(f"{key_text(entry['flags'])} is not a list")
    out["flags"] = {"items": [str(f) for f in flags], "source": source, "key": key_text(entry["flags"])}
    out["caveat"] = {"text": entry["caveat"], "sources": []}

    spec = entry["primary"]
    primary = read_difference(dig(data, spec["select"]), spec["select"])
    primary |= {"label": spec["label"], "sentence": explain.equivalence_sentence(primary["mean"], primary["ci95"], primary["ci90"], margin,
                                                                               primary["n"], primary["iqm"])}  # fmt: skip
    out["primary"] = primary
    out["versus"] = primary["sentence"]
    out["finding"] = f"d = {explain.signed(primary['mean'], 4)}, 90% interval inside ±{margin:g}" if (
        -margin < primary["ci90"][0] and primary["ci90"][1] < margin) else f"d = {explain.signed(primary['mean'], 4)}"  # fmt: skip

    spec = entry["secondary"]
    secondary = read_difference(dig(data, spec["select"]), spec["select"])
    secondary |= {"label": spec["label"], "tag": spec["tag"],
                  "sentence": explain.difference_sentence(f"{spec['label']} ({spec['tag']})", secondary["mean"], secondary["ci95"],
                                                          secondary["n"], secondary["iqm"])}  # fmt: skip
    out["secondary"] = secondary

    spec = entry["agents"]
    agents_node = dig(data, spec["select"])
    out["agents"] = []
    for agent, noise in spec["order"]:
        path = spec["select"] + [agent, noise]
        node = dig(agents_node, [agent, noise])
        row = {"agent": agent, "label": spec["labels"][agent], "noise": noise, "secondary": noise in spec.get("secondary_noises", []),
               "mean": number(dig(node, ["mean"]), path + ["mean"]), "ci95": pair(dig(node, ["ci95"]), path + ["ci95"]),
               "iqm": number(dig(node, ["iqm"]), path + ["iqm"]), "runs": int(number(dig(node, ["runs"]), path + ["runs"])),
               "learned": int(number(dig(node, ["learned"]), path + ["learned"])), "diverged": int(number(dig(node, ["diverged"]), path + ["diverged"])),
               "share": number(dig(node, ["share_of_replanner_gain"]), path + ["share_of_replanner_gain"]),
               "share_ci95": pair(dig(node, ["share_ci95"]), path + ["share_ci95"]), "key": key_text(path)}  # fmt: skip
        row["sentence"] = explain.agent_sentence(row["label"], noise, row["mean"], row["ci95"], row["iqm"], row["runs"], row["learned"],
                                                 row["diverged"], row["share"], row["share_ci95"])  # fmt: skip
        out["agents"].append(row)

    spec = entry["matched"]
    arms = dig(data, spec["select"])
    out["matched"] = []
    for name, label in spec["labels"].items():
        path = spec["select"] + [name]
        arm = read_difference(dig(arms, [name]), path) | {"name": name, "label": label, "tag": spec["tag"]}
        arm["sentence"] = explain.difference_sentence(f"{label} ({spec['tag']})", arm["mean"], arm["ci95"], arm["n"], arm["iqm"])
        out["matched"].append(arm)

    out["class_entropy"] = read_class_entropy(entry["class_entropy"], entry["agents"]["labels"], sources)


def read_class_entropy(spec: dict, agent_labels: dict, sources: Sources) -> dict:
    """Rows of a class-entropy printout: a report line names a training report, row lines give an agent's mean and interval.

    The arm a report belongs to is the preregistration in that report's header; nothing past the header is read.
    """
    source = spec["source"]
    try:
        lines = sources.load(source, "text")
    except SourceError as exc:
        return {"available": False, "source": source, "message": NOT_MEASURED if str(exc) == NOT_MEASURED else f"{NOT_MEASURED}: {exc}"}
    report_line, row_line = re.compile(spec["report_line"]), re.compile(spec["row_line"])
    rows, arm, seeds_text, report = [], None, None, None
    for number_, line in enumerate(lines, start=1):
        if match := report_line.match(line):
            report = match.group("report")
            seeds_text = match.group("seeds")
            try:
                slug = sources.header(f"{spec['report_folder']}/{report}")["prereg_slug"]
            except SourceError:
                slug = None
            arm = spec["arm_labels"].get(slug, f"report {report}") if slug else f"report {report}"
        elif (match := row_line.match(line)) and report is not None:
            g = match.groupdict()
            rows.append({"report": report, "arm": arm, "seeds": seeds_text, "agent": g["agent"], "label": agent_labels.get(g["agent"], g["agent"]),
                         "noise": g["noise"], "mean": float(g["mean"]), "lo": float(g["lo"]), "hi": float(g["hi"]),
                         "done": int(g["done"]), "total": int(g["total"]), "line": number_})  # fmt: skip
    for row in rows:
        other = next((r for r in rows if r["report"] == row["report"] and r["noise"] == row["noise"] and r["agent"] != row["agent"]), None)
        row["sentence"] = explain.class_entropy_sentence(
            row["label"], row["noise"], row["arm"], row["mean"], row["lo"], row["hi"], row["done"], row["total"],
            other["label"] if other else None, other["mean"] if other else None, other["lo"] if other else None, other["hi"] if other else None)  # fmt: skip
    return {"available": bool(rows), "source": source, "rows": rows, "message": None if rows else NOT_MEASURED}


# ---------------------------------------------------------------------------- entries


def read_entry(entry: dict, sources: Sources) -> dict:
    source = entry["source"]
    form = entry.get("format", "json")
    out = {key: entry.get(key) for key in ("id", "claim", "label", "chart", "provenance", "note", "headline", "axis_label", "x_label", "y_label")}
    out["source"] = source
    try:
        data = sources.load(source, form)
        out["n"] = seed_count(entry["n"], data, sources, source)
        if entry["chart"] in ("bars", "dots"):
            node = dig(data, entry["select"])
            out["rows"] = []
            for name in node:
                row = {"name": name, "label": row_label(entry, name)} | read_measure(node[name], entry, sources, source, entry["select"] + [name])
                row["extra"] = {label: dig(node[name], key) for label, key in entry.get("extra", {}).items()}
                out["rows"].append(row)
            explain_rows(entry, out)
        elif entry["chart"] == "lines":
            node = dig(data, entry["select"])
            xs = [k for k in node if _is_number(k)]
            out["series"] = [
                {"name": name, "label": label,
                 "points": [{"x": float(x)} | read_measure(node[x][name] if name in node[x] else {}, entry, sources, source, entry["select"] + [x, name]) for x in xs]}
                for name, label in entry["series"].items()
            ]  # fmt: skip
            explain_lines(entry, out)
        elif entry["chart"] == "equivalence":
            read_equivalence(entry, data, sources, out)
        else:
            out["fields"] = [{"name": f["name"], "label": f["label"]} | read_measure(data, f, sources, source, []) for f in entry["fields"]]
            if "sentence" in entry:
                out["sentence"] = {"text": dig(data, entry["sentence"]), "source": source, "key": key_text(entry["sentence"])}
            if "caveat" in entry:
                out["caveat"] = {"text": entry["caveat"], "sources": [caveat_source(c, sources) for c in entry.get("caveat_sources", [])]}
            if "margin" in entry:
                out["margin"] = {"value": number(dig(data, entry["margin"]), entry["margin"]), "source": source, "key": key_text(entry["margin"])}
            if "cells" in entry:
                out["cells"] = {"value": int(number(dig(data, entry["cells"]["key"]), entry["cells"]["key"])), "source": source, "key": key_text(entry["cells"]["key"])}
            if "points" in entry:
                spec = entry["points"]
                out["points"] = [
                    {"x": number(dig(cell, spec["x"]), spec["x"]), "y": number(dig(cell, spec["y"]), spec["y"]),
                     "meta": {k: cell.get(k) for k in spec["meta"]}, "key": key_text(spec["list"] + [i])}
                    for i, cell in enumerate(dig(data, spec["list"]))
                ]  # fmt: skip
                out["points_keys"] = {"x": key_text(spec["x"]), "y": key_text(spec["y"])}
            explain_fields(entry, out)
        out["available"] = True
    except SourceError as exc:
        out |= {"available": False, "message": NOT_MEASURED if str(exc) == NOT_MEASURED else f"{NOT_MEASURED}: {exc}"}
    return screen(out)


def caveat_source(spec: dict, sources: Sources) -> dict:
    try:
        verdict = dig(sources.load(spec["source"]), spec["key"])
    except SourceError as exc:
        verdict = f"{NOT_MEASURED}: {exc}" if str(exc) != NOT_MEASURED else NOT_MEASURED
    return {"label": spec["label"], "source": spec["source"], "key": key_text(spec["key"]), "value": verdict}


def forbidden(text: str) -> bool:
    lowered = text.lower()
    return any(fragment in lowered for fragment in FORBIDDEN)


def screen(value):
    """The value with every string that words an unlicensed claim replaced by NOT_SHOWN."""
    if isinstance(value, str):
        return NOT_SHOWN if forbidden(value) else value
    if isinstance(value, dict):
        return {key: screen(item) for key, item in value.items()}
    if isinstance(value, list):
        return [screen(item) for item in value]
    return value


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def capabilities(root: Path, manifest: Path = MANIFEST) -> dict:
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    sources = Sources(root)
    entries = [read_entry(entry, sources) for entry in spec["entries"]]
    claims = {entry["claim"] for entry in entries if entry.get("claim")}
    pending = [card for card in spec.get("pending", []) if card["claim"] not in claims]
    return {"entries": entries, "pending": pending, "manifest": manifest.name}
