"""The ``openvox`` command.

    openvox config check [FILE]   validate a config, print the resolved values
    openvox config default        print a complete default config
    openvox devices               list audio devices
    openvox health [FILE]         start a runtime and print its health
    openvox bench [--only stt]    run benchmarks, write JSON
    openvox duplex eval           compare echo cancellers on a simulated room
    openvox duplex check          measure them on your own speakers and microphone

The per-engine demos (``openvox-stt-demo`` ...) are unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings


from openvox.core.config_schema import to_toml


def _cmd_config(args) -> int:
    from openvox.core.config import load_config, OpenVoxConfig
    from openvox.core.config_schema import (
        get_config_value,
        load_or_default,
        save_config,
        set_config_value,
    )
    from openvox.core.errors import ConfigError
    if args.action == "default":
        print(to_toml(OpenVoxConfig()))
        return 0
    if args.action == "cli":
        from openvox.cli.config_tui import run_config_cli
        return run_config_cli(args.file)
    if args.action == "dash":
        from openvox.cli.config_dash import run_config_dashboard
        return run_config_dashboard(args.file, port=args.port, open_browser=not args.no_browser)
    if args.action == "get":
        if not args.file:
            print("error: specify section.key (e.g. openvox config get stt.model)", file=sys.stderr)
            return 2
        cfg, _ = load_or_default(args.target_file)
        try:
            val = get_config_value(cfg, args.file)
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(val) if args.json else val)
        return 0
    if args.action == "set":
        if not args.file or args.value is None:
            print("error: usage: openvox config set <section.key> <value> [--target FILE]", file=sys.stderr)
            return 2
        cfg, path = load_or_default(args.target_file)
        try:
            updated = set_config_value(cfg, args.file, args.value)
            written = save_config(updated, path)
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"OK: {args.file} = {get_config_value(updated, args.file)!r} (saved to {written})")
        return 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            cfg = load_config(args.file)
        except ConfigError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    for w in caught:
        print(f"warning: {w.message}", file=sys.stderr)
    if args.json:
        print(json.dumps(cfg.as_dict(), indent=2))
    else:
        print(to_toml(cfg))
    print(f"OK: {args.file or 'defaults'} is valid", file=sys.stderr)
    return 0


def _cmd_devices(args) -> int:
    from openvox.audio.hal.devices import list_devices
    devices = list_devices()
    if args.json:
        print(json.dumps([d.__dict__ for d in devices], indent=2))
        return 0
    if not devices:
        print("no audio devices found (is sounddevice installed?)")
        return 1
    for d in devices:
        mark = ("<in " if d.is_default_input else "    ") + ("out>" if d.is_default_output else "    ")
        print(f"{d.id:>3} {mark} in={d.max_input_channels:<2} out={d.max_output_channels:<2} "
              f"{int(d.default_sample_rate):>6} Hz  {d.name}  [{d.host_api}]")
    return 0


def _cmd_health(args) -> int:
    from openvox.core.config import load_config
    from openvox.core.errors import ConfigError
    from openvox.core.runtime import Runtime
    try:
        rt = Runtime(load_config(args.file))
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    with rt:
        if args.capture:
            try:
                rt.capture_bus()
            except Exception as exc:
                print(f"capture failed: {exc}", file=sys.stderr)
        print(json.dumps(rt.health(), indent=2, default=str))
    return 0


def _cmd_bench(args) -> int:
    from openvox.cli.bench import run
    report = run(args)
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"wrote {args.out}", file=sys.stderr)
    print(text)
    return 0 if all(r["status"] != "error" for r in report["results"].values()) else 1


def _cmd_tune(args) -> int:
    from openvox.stt.engine.tune import tune_whisper
    goals = ["speed", "balanced", "accuracy"] if args.goal == "all" else [args.goal]
    reports = []
    for goal in goals:
        if goal == "accuracy":
            from openvox.core.devices import choose_compute_type, resolve_device
            c = choose_compute_type(resolve_device(args.device), model=args.model, goal=goal)
            reports.append({"goal": goal, "best": c.compute_type, "reason": c.reason})
            continue
        r = tune_whisper(args.model, args.device, goal, repeat=args.repeat)
        reports.append(r)
        print(f"{goal:>9}: best = {r.get('best') or r.get('fallback')}", file=sys.stderr)
        for ct, res in r["results"].items():
            print(f"           {ct:<14} {res.get('median_ms', res.get('error'))}", file=sys.stderr)
    print(json.dumps(reports, indent=2))
    return 0


def _cmd_duplex(args) -> int:
    from openvox.audio.duplex import evaluate as ev
    backends = tuple(args.backends)
    if args.action == "eval":
        scenarios = ev.soak_scenarios(args.soak_minutes) if args.soak_minutes else ev.SCENARIOS
        report = ev.evaluate(backends=backends, scenarios=scenarios, warmup_s=args.warmup)
        if args.json:
            print(json.dumps(report, indent=2))
        elif args.soak_minutes:
            for b, r in report["backends"].items():
                if r["status"] != "ok":
                    print(f"{b}: {r['status']} ({r.get('reason', '')})")
                    continue
                rows = r["scenarios"].values()
                erle = sorted(x["erle_db"] for x in rows)
                print(f"{b:<7} false barge-ins in {args.soak_minutes:g} min: "
                      f"{sum(x['false_barge_ins'] for x in rows)}   ERLE min/median "
                      f"{erle[0]}/{erle[len(erle) // 2]} dB   {r['x_realtime']}x real time")
        else:
            print(ev.format_table(report))
        return 0
    print(f"Playing {args.seconds:g} s of speech through the speakers and recording. "
          "Please stay quiet.", file=sys.stderr)
    rec = ev.record_room(args.seconds, input_device=args.input_device,
                         output_device=args.output_device, level=args.level)
    report = ev.evaluate_recording(rec, backends=backends)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"echo level over room noise: {report['echo_over_noise_db']} dB "
          f"(detector: {report['detector']})")
    for b, r in report["backends"].items():
        if r["status"] != "ok":
            print(f"  {b:<7} {r['status']}: {r.get('reason', '')}")
        else:
            print(f"  {b:<7} ERLE {r['erle_db']:>5} dB   false barge-ins {r['false_barge_ins']} "
                  f"({r['false_after_warmup']} after the 2.5 s warm-up)")
    return 0


def _cmd_quality(args) -> int:
    from openvox.eval import quality
    rep = quality.run_quality(stt_model=args.stt_model, device=args.device,
                              compute_type=args.compute_type)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"Whisper {rep['stt_model']} ({rep['device']}/{rep['compute_type']}), "
              f"{rep['sentences']} sentences x {len(rep['voices'])} voices, {rep['seconds']} s")
        print(f"  WER clean {rep['wer']['clean']:.1%}   noisy ({rep['noise_snr_db']:.0f} dB SNR) "
              f"{rep['wer']['noisy']:.1%}")
        print(f"  clipped samples {rep['clipped_fraction']:.2e}   peak {rep['peak']:.3f}")
        for r in rep["errors"][:12]:
            print(f"  [{r['voice']}/{r['condition']}] {r['ref']!r} -> {r['hyp']!r}")
    if args.save_baseline:
        print("baseline saved to", quality.save_baseline(rep, args.baseline))
    if args.check:
        problems = quality.compare(rep, quality.load_baseline(args.baseline))
        for p in problems:
            print("REGRESSION:", p)
        return 1 if problems else 0
    return 0


def _cmd_models(args) -> int:
    from openvox.models.manifest import list_builtin_manifests
    from openvox.models.store import ModelStore
    if args.action == "catalog":
        items = [m.to_dict() for m in list_builtin_manifests()]
        if args.json:
            print(json.dumps(items, indent=2))
        else:
            for m in items:
                print(f"{m['model_id']}@{m['version']}  task={m['task']}  backend={m['backend']}  est={m['estimated_mb']}MB")
        return 0
    store = ModelStore(root=args.store)
    if args.action == "import":
        if not args.model_id:
            raise SystemExit("openvox models import <model_id>   (see 'openvox models catalog')")
        from openvox.models.local import import_model
        inst = import_model(args.model_id, store=store)
        total = sum(f.size for f in inst.manifest.files)
        print(f"imported {inst.manifest.model_id}@{inst.manifest.version}: "
              f"{len(inst.manifest.files)} files, {total / 1e6:.1f} MB, SHA-256 recorded, pinned")
        return 0
    if args.action == "list":
        items = [{"model_id": i.manifest.model_id, "version": i.manifest.version,
                  "pinned": i.pinned, "path": i.path} for i in store.list()]
        print(json.dumps(items, indent=2) if args.json else "\n".join(
            f"{x['model_id']}@{x['version']} {'[pinned]' if x['pinned'] else ''}  {x['path']}" for x in items
        ) or "(no installed models)")
        return 0
    if not args.model_id:
        print(f"error: model_id is required for {args.action}", file=sys.stderr)
        return 2
    if args.action == "verify":
        res = store.verify(args.model_id, args.version, full_hash=True)
        print(json.dumps(res.__dict__, indent=2))
        return 0 if res.ok else 1
    if args.action == "pin":
        if not args.version:
            print("error: --version is required for pin", file=sys.stderr)
            return 2
        inst = store.pin(args.model_id, args.version)
        print(f"pinned {inst.manifest.model_id}@{inst.manifest.version}")
        return 0
    if args.action == "rollback":
        inst = store.rollback(args.model_id)
        print(f"rolled back {inst.manifest.model_id} to {inst.manifest.version}")
        return 0
    if args.action == "remove":
        n = store.remove(args.model_id, args.version, force=args.force)
        print(f"removed {n} model version(s)")
        return 0
    return 0


def _cmd_bundle(args) -> int:
    from openvox.models.bundle import create_bundle, generate_keypair, install_bundle, verify_bundle
    from openvox.models.store import ModelStore
    if args.action == "keygen":
        sk, pk = generate_keypair()
        print(json.dumps({"private_key": sk, "public_key": pk}, indent=2))
        return 0
    if not args.target:
        print(f"error: bundle path is required for {args.action}", file=sys.stderr)
        return 2
    store = ModelStore(root=args.store, sovereign=args.sovereign)
    if args.action == "create":
        out = create_bundle(store, args.models, args.target, private_key=args.key)
        print(out)
        return 0
    keys = [args.key] if args.key else None
    if args.action == "verify":
        res = verify_bundle(args.target, trusted_keys=keys, sovereign=args.sovereign)
        print(json.dumps({"signed": res.signed, "models": res.models}, indent=2))
        return 0
    installed = install_bundle(store, args.target, trusted_keys=keys, sovereign=args.sovereign)
    print(json.dumps([f"{m.manifest.model_id}@{m.manifest.version}" for m in installed], indent=2))
    return 0


def _cmd_profiles(args) -> int:
    from openvox.enroll.profile import VoiceProfile
    from openvox.profiles.manager import ProfileManager
    pm = ProfileManager(root=args.dir)
    if args.action == "list":
        items = [e.__dict__ for e in pm.list()]
        print(json.dumps(items, indent=2) if args.json else "\n".join(
            f"{e['profile_id']}  {e['name']}  v{e['schema']}  score={e['score']:.3f}" for e in items
        ) or "(no profiles)")
        return 0
    if not args.target:
        print(f"error: target is required for {args.action}", file=sys.stderr)
        return 2
    if args.action == "inspect":
        print(json.dumps(VoiceProfile.inspect(args.target), indent=2))
        return 0
    if args.action == "import":
        e = pm.import_profile(args.target, name=args.name)
        print(json.dumps(e.__dict__, indent=2))
        return 0
    if args.action == "export":
        if not args.dest:
            print("error: destination path required for export", file=sys.stderr)
            return 2
        print(pm.export_profile(args.target, args.dest))
        return 0
    if args.action == "delete":
        return 0 if pm.delete(args.target) else 1
    if args.action == "migrate":
        if not args.dest:
            print("error: destination path required for migrate", file=sys.stderr)
            return 2
        pm.migrate(args.target, args.dest)
        print(args.dest)
        return 0
    return 0


def _cmd_cache(args) -> int:
    from openvox._paths import purge_cache
    max_age_s = args.max_age_days * 86400.0 if args.max_age_days is not None else None
    max_bytes = int(args.max_mb * 1024 * 1024) if args.max_mb is not None else None
    res = purge_cache(args.sub, max_age_s=max_age_s, max_bytes=max_bytes)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_daemon(args) -> int:
    if args.print_systemd:
        from openvox.integrations.daemon.services import render_systemd_unit
        print(render_systemd_unit(args.config or "/etc/openvox/openvox.toml"))
        return 0
    from openvox.core.config import load_config
    from openvox.core.runtime import Runtime
    from openvox.integrations.daemon.server import OpenVoxDaemon
    cfg = load_config(args.config)
    with Runtime(cfg) as rt:
        daemon = OpenVoxDaemon(rt, socket_path=args.socket, host=args.host, port=args.port)
        daemon.start()
        if args.socket is None:
            print(f"OpenVox daemon on {daemon.address[0]}:{daemon.address[1]}; clients authenticate "
                  f"with the token in {daemon.token_path}", file=sys.stderr)
        daemon.serve_forever()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="openvox", description="OpenVox offline voice engine")
    p.add_argument("--config", dest="config_mode", choices=["cli", "dash"], default=None,
                   help="Open unified config editor: 'cli' (terminal) or 'dash' (web dashboard)")
    p.add_argument("--file", dest="config_file", default=None,
                   help="Target TOML config file when using --config cli|dash")
    p.add_argument("--port", dest="dash_port", type=int, default=8770,
                   help="Port for --config dash (default: 8770)")
    p.add_argument("--no-browser", dest="no_browser", action="store_true",
                   help="Do not auto-open browser for --config dash")
    sub = p.add_subparsers(dest="command", required=False)

    c = sub.add_parser("config", help="validate, print, or edit configuration")
    c.add_argument("action", choices=["check", "default", "cli", "dash", "get", "set"])
    c.add_argument("file", nargs="?", help="TOML config file or section.key for get/set")
    c.add_argument("value", nargs="?", help="New value for 'config set section.key value'")
    c.add_argument("--target", dest="target_file", default=None,
                   help="TOML file path for 'config get/set'")
    c.add_argument("--port", type=int, default=8770)
    c.add_argument("--no-browser", action="store_true")
    c.add_argument("--json", action="store_true")
    c.set_defaults(fn=_cmd_config)

    d = sub.add_parser("devices", help="list audio devices")
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=_cmd_devices)

    h = sub.add_parser("health", help="start a runtime and print its health")
    h.add_argument("file", nargs="?")
    h.add_argument("--capture", action="store_true", help="also open the input device")
    h.set_defaults(fn=_cmd_health)

    t = sub.add_parser("tune", help="measure the fastest Whisper precision on this machine")
    t.add_argument("--model", default="distil-large-v3")
    t.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"])
    t.add_argument("--goal", default="speed", choices=["speed", "balanced", "accuracy", "all"])
    t.add_argument("--repeat", type=int, default=3)
    t.set_defaults(fn=_cmd_tune)

    dx = sub.add_parser("duplex", help="evaluate echo cancellation")
    dx.add_argument("action", choices=["eval", "check"])
    dx.add_argument("--backends", nargs="+", default=["none", "numpy", "webrtc", "hybrid"],
                    choices=["none", "numpy", "webrtc", "hybrid", "dtln", "hybrid-dtln"])
    dx.add_argument("--soak-minutes", type=float, default=0,
                    help="eval: randomized echo-only rooms of this total length")
    dx.add_argument("--warmup", type=float, default=2.0, help="eval: warm-up guard seconds")
    dx.add_argument("--seconds", type=float, default=12.0, help="check: recording length")
    dx.add_argument("--level", type=float, default=0.3, help="check: playback RMS level")
    dx.add_argument("--input-device", default=None)
    dx.add_argument("--output-device", default=None)
    dx.add_argument("--json", action="store_true")
    dx.set_defaults(fn=_cmd_duplex)

    m = sub.add_parser("models", help="manage offline model store")
    m.add_argument("action", choices=["list", "catalog", "import", "verify", "remove", "pin", "rollback"])
    m.add_argument("model_id", nargs="?")
    m.add_argument("--version", default=None)
    m.add_argument("--store", default=None)
    m.add_argument("--force", action="store_true")
    m.add_argument("--json", action="store_true")
    m.set_defaults(fn=_cmd_models)

    bu = sub.add_parser("bundle", help="create, verify, or install signed .ovxbundle archives")
    bu.add_argument("action", choices=["keygen", "create", "verify", "install"])
    bu.add_argument("target", nargs="?", help="bundle archive path")
    bu.add_argument("--models", nargs="+", default=[])
    bu.add_argument("--key", default=None, help="private key (create) or trusted public key (verify/install)")
    bu.add_argument("--store", default=None)
    bu.add_argument("--sovereign", action="store_true")
    bu.add_argument("--json", action="store_true")
    bu.set_defaults(fn=_cmd_bundle)

    pr = sub.add_parser("profiles", help="manage .ovx voice profiles")
    pr.add_argument("action", choices=["list", "inspect", "import", "export", "delete", "migrate"])
    pr.add_argument("target", nargs="?")
    pr.add_argument("dest", nargs="?")
    pr.add_argument("--name", default=None)
    pr.add_argument("--dir", default=None)
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(fn=_cmd_profiles)

    ca = sub.add_parser("cache", help="purge cached audio artifacts")
    ca.add_argument("action", choices=["purge"])
    ca.add_argument("--sub", default="enhance/cache")
    ca.add_argument("--max-age-days", type=float, default=None)
    ca.add_argument("--max-mb", type=float, default=None)
    ca.add_argument("--json", action="store_true")
    ca.set_defaults(fn=_cmd_cache)

    dm = sub.add_parser("daemon", help="run the headless OpenVox IPC daemon")
    dm.add_argument("--config", default=None)
    dm.add_argument("--socket", default=None)
    dm.add_argument("--host", default="127.0.0.1")
    dm.add_argument("--port", type=int, default=8765)
    dm.add_argument("--print-systemd", action="store_true")
    dm.set_defaults(fn=_cmd_daemon)

    from openvox.cli.bench import BENCHMARKS
    q = sub.add_parser("quality", help="speech quality corpus: WER and clipping vs. a baseline")
    q.add_argument("--stt-model", default="base")
    q.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    q.add_argument("--compute-type", default="int8")
    q.add_argument("--check", action="store_true", help="exit 1 on a regression vs. the baseline")
    q.add_argument("--save-baseline", action="store_true", help="record this run as the baseline")
    q.add_argument("--baseline", help="baseline file (default: the one shipped with OpenVox)")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=_cmd_quality)

    b = sub.add_parser("bench", help="run benchmarks")
    b.add_argument("--only", nargs="+", choices=sorted(BENCHMARKS))
    b.add_argument("--repeat", type=int, default=5)
    b.add_argument("--stt-model", default="base")
    b.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"])
    b.add_argument("--compute-type", default=None,
                   help="Whisper compute type (default: automatic per device)")
    b.add_argument("--precision-goal", default="speed", choices=["speed", "balanced", "accuracy"])
    b.add_argument("--out", help="write the JSON report to this file")
    b.set_defaults(fn=_cmd_bench)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config_mode == "cli":
        from openvox.cli.config_tui import run_config_cli
        return run_config_cli(args.config_file)
    if args.config_mode == "dash":
        from openvox.cli.config_dash import run_config_dashboard
        return run_config_dashboard(
            args.config_file, port=args.dash_port, open_browser=not args.no_browser
        )
    if args.command is None:
        parser.print_help()
        return 2
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
