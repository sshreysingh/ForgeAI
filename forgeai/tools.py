"""Tool Registry and deterministic tool-selection / execution runtime."""

from __future__ import annotations

import ast
import csv
import operator
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from forgeai.schemas import DocumentInventory, RequirementsDoc, SelectedTool


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters_schema: dict[str, str]
    usage_hint: str


TOOL_SPECS: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Search, filter, or list rows in CSV files inside the knowledge base.",
        parameters_schema={
            "filename": "optional CSV filename (or blank to search all CSVs)",
            "query": "substring or column=value filter, e.g. 'valve' or 'part_id=SP-104'",
            "limit": "max rows to return (default 10)",
        },
        usage_hint="Attach ONLY when .csv files exist in docs and the brief asks for structured tabular/catalogue lookup.",
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate exact arithmetic expressions (+, -, *, /, **, %, round, min, max, sum).",
        parameters_schema={"expression": "math expression string, e.g. '(145.50 * 4) + 85'"},
        usage_hint="Attach ONLY when the brief involves arithmetic, cost totals, quotas, or unit conversions.",
    ),
    "open_meteo": ToolSpec(
        name="open_meteo",
        description="Fetch live weather & wind forecast for a city/port via Open-Meteo keyless HTTP API.",
        parameters_schema={"location": "city or port name, e.g. 'Singapore' or 'Rotterdam'"},
        usage_hint="Attach ONLY when the brief explicitly requires live weather, wind, or port forecast conditions.",
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Get today's current date and optionally add days or compute days until a target ISO date.",
        parameters_schema={
            "add_days": "optional integer days to add to today (e.g. 14)",
            "target_date": "optional YYYY-MM-DD date to calculate days difference from today",
        },
        usage_hint="Attach ONLY when queries depend on today's date, active deadlines, expiry, or delivery ETA dates.",
    ),
}


def format_tool_catalog() -> str:
    lines: list[str] = []
    for spec in TOOL_SPECS.values():
        params = ", ".join(f"{k}: {v}" for k, v in spec.parameters_schema.items())
        lines.append(
            f"- {spec.name}: {spec.description}\n  Params: {{{params}}}\n  Rule: {spec.usage_hint}"
        )
    return "\n".join(lines)


# --- Safe AST Calculator ---

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "round": round,
    "min": min,
    "max": max,
    "abs": abs,
    "sum": sum,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.List):
        return [_eval_ast(e) for e in node.elts]  # type: ignore[return-value]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        args = [_eval_ast(a) for a in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


def run_calculator(expression: str) -> dict[str, Any]:
    expr = expression.strip().replace(",", "")
    if not expr:
        return {"error": "Empty expression"}
    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_ast(tree)
        if result.is_integer():
            formatted: int | float = int(result)
        else:
            formatted = round(result, 4)
        return {"expression": expression, "result": formatted}
    except Exception as exc:
        return {"expression": expression, "error": f"Invalid arithmetic expression: {exc}"}


# --- CSV Lookup ---

def run_csv_lookup(
    docs_dir: str | Path,
    query: str = "",
    filename: str = "",
    limit: int = 10,
) -> dict[str, Any]:
    root = Path(docs_dir)
    csv_files = sorted(root.rglob("*.csv"))
    if filename:
        csv_files = [p for p in csv_files if p.name.lower() == Path(filename).name.lower() or p.relative_to(root).as_posix() == filename]
    if not csv_files:
        return {"error": "No matching CSV files found in document directory", "matches": []}

    q = (query or "").strip()
    col_filter: tuple[str, str] | None = None
    if "=" in q:
        k, v = q.split("=", 1)
        col_filter = (k.strip().lower(), v.strip().lower())

    terms = [t for t in re.findall(r"[a-z0-9._-]+", q.lower()) if len(t) >= 2]
    matches: list[dict[str, Any]] = []

    for path in csv_files:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if col_filter:
                    ck, cv = col_filter
                    hit = any(ck == col.lower() and cv in str(val).lower() for col, val in row.items())
                elif terms:
                    blob = " ".join(f"{k} {v}" for k, v in row.items()).lower()
                    hit = all(t in blob for t in terms)
                    if not hit and len(terms) > 1:
                        hit = sum(1 for t in terms if t in blob) >= max(1, len(terms) // 2)
                else:
                    hit = True
                if hit:
                    matches.append({"source": path.relative_to(root).as_posix(), **row})
                if len(matches) >= max(1, min(limit, 25)):
                    break

    return {
        "files_searched": [p.relative_to(root).as_posix() for p in csv_files],
        "query": query,
        "match_count": len(matches),
        "matches": matches,
    }


# --- Current Date ---

def run_current_date(add_days: int | None = None, target_date: str | None = None) -> dict[str, Any]:
    today = date.today()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: dict[str, Any] = {
        "today": today.isoformat(),
        "weekday": today.strftime("%A"),
        "utc_now": now_utc,
    }
    if add_days is not None:
        try:
            days = int(add_days)
            projected = today + timedelta(days=days)
            out["projected_date"] = projected.isoformat()
            out["projected_weekday"] = projected.strftime("%A")
            out["added_days"] = days
        except (TypeError, ValueError):
            out["add_days_error"] = f"Invalid integer: {add_days}"
    if target_date:
        try:
            tgt = date.fromisoformat(str(target_date).strip()[:10])
            out["target_date"] = tgt.isoformat()
            out["days_from_today"] = (tgt - today).days
        except ValueError:
            out["target_date_error"] = f"Invalid ISO date (expected YYYY-MM-DD): {target_date}"
    return out


# --- Open-Meteo Public Keyless HTTP API ---

def run_open_meteo(location: str) -> dict[str, Any]:
    loc = (location or "").strip()
    if not loc:
        return {"error": "location is required"}
    try:
        with httpx.Client(timeout=10.0) as client:
            geo = client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": loc, "count": 1, "language": "en", "format": "json"},
            )
            geo.raise_for_status()
            gdata = geo.json()
            results = gdata.get("results") or []
            if not results:
                return {"error": f"Location not found: {loc}"}
            top = results[0]
            lat, lon = top["latitude"], top["longitude"]

            fc = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,wind_speed_10m,wind_gusts_10m,precipitation,weather_code",
                    "daily": "temperature_2m_max,temperature_2m_min,wind_speed_10m_max,precipitation_sum",
                    "forecast_days": 3,
                    "timezone": "auto",
                },
            )
            fc.raise_for_status()
            fdata = fc.json()
        return {
            "location": top.get("name"),
            "country": top.get("country"),
            "latitude": lat,
            "longitude": lon,
            "current": fdata.get("current", {}),
            "daily_3day": fdata.get("daily", {}),
        }
    except Exception as exc:
        return {"location": loc, "error": f"Open-Meteo API request failed: {exc}"}


def execute_tool(name: str, args: dict[str, Any], docs_dir: str | Path) -> dict[str, Any]:
    """Execute a registered tool safely."""
    if name == "csv_lookup":
        return run_csv_lookup(
            docs_dir=docs_dir,
            query=str(args.get("query", "")),
            filename=str(args.get("filename", "")),
            limit=int(args.get("limit", 10) or 10),
        )
    if name == "calculator":
        return run_calculator(str(args.get("expression", "")))
    if name == "current_date":
        return run_current_date(
            add_days=args.get("add_days"),
            target_date=args.get("target_date"),
        )
    if name == "open_meteo":
        return run_open_meteo(str(args.get("location", "")))
    return {"error": f"Unknown tool: {name}"}


def validate_tool_selection(
    proposed: list[SelectedTool],
    requirements: RequirementsDoc,
    inventory: DocumentInventory,
) -> tuple[list[SelectedTool], dict[str, str]]:
    """Deterministic guard rejecting unnecessary or unsupported tools."""
    brief_and_scope = " ".join(
        [
            requirements.brief,
            requirements.scope,
            " ".join(requirements.must_answer_topics),
            " ".join(requirements.requested_capabilities),
        ]
    ).lower()

    has_csv = any(d.file_type == "csv" for d in inventory.documents)
    weather_kw = bool(
        re.search(r"\b(weather|forecast|wind|storm|rain|temperature|meteorolog|sea state|port conditions)\b", brief_and_scope)
    )
    calc_kw = bool(
        re.search(r"\b(calculat|total|cost|price|sum|budget|qty|quantity|quot|discount|tax|freight|convert|margin|percentage|ratio|arithmetic|compute|reimburse)\b", brief_and_scope)
    )
    date_kw = bool(
        re.search(r"\b(today|current date|eta|delivery date|deadline|expir|lead time|lead-time|schedule|upcoming|active now|as of today)\b", brief_and_scope)
    )

    accepted: list[SelectedTool] = []
    rejected: dict[str, str] = {}
    seen: set[str] = set()

    for item in proposed:
        name = item.name.strip()
        if name in seen:
            continue
        seen.add(name)
        if name not in TOOL_SPECS:
            rejected[name] = "Unknown tool not in registry."
            continue
        if not item.justification_quote or len(item.justification_quote.strip()) < 6:
            rejected[name] = "Missing justification quote from brief/requirements."
            continue

        if name == "csv_lookup":
            if not has_csv:
                rejected[name] = "No CSV files exist in the document folder."
                continue
            accepted.append(item)
        elif name == "open_meteo":
            if not weather_kw:
                rejected[name] = "Brief/requirements do not ask for weather, wind, or port meteorological forecasts."
                continue
            accepted.append(item)
        elif name == "calculator":
            if not calc_kw:
                rejected[name] = "Brief/requirements do not ask for numeric calculations, pricing, or arithmetic."
                continue
            accepted.append(item)
        elif name == "current_date":
            if not date_kw:
                rejected[name] = "Brief/requirements do not depend on today's date, deadlines, or delivery ETA."
                continue
            accepted.append(item)

    # Also record explicitly unattached tools from registry for auditability
    accepted_names = {t.name for t in accepted}
    for spec_name in TOOL_SPECS:
        if spec_name not in accepted_names and spec_name not in rejected:
            rejected[spec_name] = "Not requested by brief or not required for grounded task execution."

    return accepted, rejected
