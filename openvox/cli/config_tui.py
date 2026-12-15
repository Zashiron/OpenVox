"""Interactive terminal configuration editor for OpenVox (``openvox --config cli``)."""
from __future__ import annotations

import os
from typing import Any, Callable

from openvox.core.config import OpenVoxConfig
from openvox.core.config_schema import (
    describe_schema,
    diff_config,
    get_config_value,
    load_or_default,
    save_config,
    set_config_value,
    to_toml,
)
from openvox.core.errors import ConfigError


def _fmt_val(v: Any) -> str:
    if v is None:
        return "(unset)"
    if isinstance(v, bool):
        return "true" if v else "false"
    return repr(v) if isinstance(v, str) else str(v)


def _fmt_constraints(f: dict[str, Any]) -> str:
    parts = [f["type"]]
    if f["nullable"]:
        parts[0] += "|none"
    if f["choices"]:
        parts.append("choices=" + "|".join(f["choices"]))
    elif f["min"] is not None or f["max"] is not None:
        lo = "" if f["min"] is None else str(f["min"])
        hi = "" if f["max"] is None else str(f["max"])
        parts.append(f"range=[{lo}..{hi}]")
    return ", ".join(parts)


def run_config_cli(path: str | os.PathLike | None = None, *,
                   input_fn: Callable[[str], str] | None = None,
                   output_fn: Callable[[str], None] | None = None) -> int:
    """Interactive CLI editor for the unified OpenVox configuration."""
    read_in = input_fn if input_fn is not None else input
    out_fn = output_fn if output_fn is not None else print
    cfg, target_path = load_or_default(path)
    dirty = False
    current_section: str | None = None

    def output_fn(msg: str) -> None:
        out_fn(msg)

    def show_sections() -> None:
        schema = describe_schema(cfg)
        diffs = diff_config(cfg)
        output_fn("")
        output_fn(f"OpenVox Config Editor  [{target_path}]" + (" *" if dirty else ""))
        output_fn("-" * 72)
        for idx, sec in enumerate(schema, start=1):
            name = sec["section"]
            changed = sum(1 for f in sec["fields"] if f["path"] in diffs)
            badge = f" ({changed} modified)" if changed else ""
            output_fn(f"  {idx:>2}. [{name}]{badge:<16} {sec['description']}")
        output_fn("-" * 72)
        output_fn("Commands: <number|section> inspect | set <sec.key> <val> | get <sec.key> | "
                  "diff | reset [sec|sec.key|all] | toml | save | quit")

    def show_section(sec_name: str) -> None:
        schema = {s["section"]: s for s in describe_schema(cfg)}
        sec = schema[sec_name]
        output_fn("")
        output_fn(f"[{sec_name}] — {sec['description']}")
        for idx, f in enumerate(sec["fields"], start=1):
            mark = "*" if f["value"] != f["default"] else " "
            output_fn(
                f"  {idx:>2}.{mark} {f['key']:<24} = {_fmt_val(f['value']):<18} "
                f"({_fmt_constraints(f)})"
            )
            if f["description"]:
                output_fn(f"       {f['description']}")
        output_fn("Commands: <number> edit field | set <key> <val> | back | save | quit")

    show_sections()
    while True:
        prompt = f"openvox({current_section or 'config'})> "
        try:
            raw = read_in(prompt)
        except EOFError:
            break
        except KeyboardInterrupt:
            output_fn("")
            break

        line = raw.strip()
        if not line:
            continue
        lower = line.lower()

        if lower in ("q", "quit", "exit"):
            if dirty:
                output_fn("Unsaved changes! Type 'save' to write, or 'quit!' to discard.")
                continue
            break
        if lower == "quit!":
            break

        if lower in ("back", "b", "list", "ls"):
            current_section = None
            show_sections()
            continue

        if lower in ("help", "h", "?"):
            if current_section:
                show_section(current_section)
            else:
                show_sections()
            continue

        if lower == "diff":
            diffs = diff_config(cfg)
            if not diffs:
                output_fn("(all settings match defaults)")
            else:
                for k, (dv, cv) in sorted(diffs.items()):
                    output_fn(f"  {k}: {_fmt_val(dv)} -> {_fmt_val(cv)}")
            continue

        if lower == "toml":
            output_fn(to_toml(cfg))
            continue

        if lower == "check":
            try:
                cfg.validate()
                output_fn("OK: configuration is valid.")
            except ConfigError as exc:
                output_fn(f"error: {exc}")
            continue

        if lower == "save" or lower.startswith("save "):
            save_target = line[5:].strip() if lower.startswith("save ") else target_path
            try:
                written = save_config(cfg, save_target)
                target_path = written
                dirty = False
                output_fn(f"Saved configuration to {written}")
            except Exception as exc:
                output_fn(f"error saving config: {exc}")
            continue

        if lower == "reset" or lower.startswith("reset "):
            arg = line[6:].strip() if lower.startswith("reset ") else "all"
            defaults = OpenVoxConfig()
            try:
                if arg == "all":
                    cfg = defaults
                elif "." in arg:
                    cfg = set_config_value(cfg, arg, get_config_value(defaults, arg))
                elif current_section and arg not in {s["section"] for s in describe_schema(cfg)}:
                    cfg = set_config_value(cfg, f"{current_section}.{arg}",
                                           get_config_value(defaults, f"{current_section}.{arg}"))
                else:
                    sec_obj = getattr(defaults, arg, None)
                    if sec_obj is None:
                        raise ConfigError(f"unknown section or key: {arg!r}")
                    import dataclasses
                    cfg = OpenVoxConfig(**{
                        **{s["section"]: getattr(cfg, s["section"]) for s in describe_schema(cfg)},
                        arg: dataclasses.replace(sec_obj),
                    })
                dirty = True
                output_fn(f"Reset {arg} to default(s).")
            except Exception as exc:
                output_fn(f"error: {exc}")
            continue

        if lower.startswith("get "):
            key = line[4:].strip()
            if current_section and "." not in key:
                key = f"{current_section}.{key}"
            try:
                val = get_config_value(cfg, key)
                output_fn(f"{key} = {_fmt_val(val)}")
            except ConfigError as exc:
                output_fn(f"error: {exc}")
            continue

        if lower.startswith("set "):
            rest = line[4:].strip()
            parts = rest.split(None, 1)
            if len(parts) != 2:
                output_fn("usage: set <section.key> <value>")
                continue
            key, raw_val = parts[0], parts[1]
            if current_section and "." not in key:
                key = f"{current_section}.{key}"
            try:
                cfg = set_config_value(cfg, key, raw_val)
                dirty = True
                output_fn(f"OK: {key} = {_fmt_val(get_config_value(cfg, key))}")
            except ConfigError as exc:
                output_fn(f"error: {exc}")
            continue

        # Navigation by section name or numeric index
        schema = describe_schema(cfg)
        sec_names = [s["section"] for s in schema]
        if current_section is None:
            if line.isdigit():
                idx = int(line) - 1
                if 0 <= idx < len(sec_names):
                    current_section = sec_names[idx]
                    show_section(current_section)
                    continue
            if lower in sec_names:
                current_section = lower
                show_section(current_section)
                continue
        else:
            sec = next(s for s in schema if s["section"] == current_section)
            fields = sec["fields"]
            if line.isdigit():
                idx = int(line) - 1
                if 0 <= idx < len(fields):
                    f = fields[idx]
                    output_fn(f"Editing {f['path']} ({_fmt_constraints(f)}, current={_fmt_val(f['value'])}, default={_fmt_val(f['default'])})")
                    if f["description"]:
                        output_fn(f"  {f['description']}")
                    try:
                        val_in = read_in("New value (blank to cancel, 'none' to unset if nullable): ")
                    except (EOFError, KeyboardInterrupt):
                        output_fn("")
                        continue
                    if val_in != "":
                        try:
                            cfg = set_config_value(cfg, f["path"], val_in)
                            dirty = True
                            output_fn(f"OK: {f['path']} = {_fmt_val(get_config_value(cfg, f['path']))}")
                        except ConfigError as exc:
                            output_fn(f"error: {exc}")
                    continue
            if lower in sec_names:
                current_section = lower
                show_section(current_section)
                continue

        output_fn("Unknown command. Type 'help' for commands.")

    return 0
