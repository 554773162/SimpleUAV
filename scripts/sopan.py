"""Independent SOPAN protocol. Only run contacts a controller or model."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT/"src"))

from portable_experiments.core import digest, read, save, verify_bundle
from lightning_vln.adapters.uavon import sopan as protocol
from lightning_vln.core.simulator import AirSimWorld
from lightning_vln.core.sopan.objects import SAMMasker
from lightning_vln.core.sopan.semantic import RadioEncoder
from lightning_vln.core.sopan.vlm import Qwen, PROMPTS


def hash_value(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
        return h.hexdigest()


def check():
    verify_bundle(ROOT/"src")
    ids = protocol.sample_ids()
    checksum = sha256(json.dumps(list(ids.values())).encode()).hexdigest()
    if checksum != "6a8111022a50b9e9d83b5c22cb4fdd5ead5e6328880f630a75b047e41516da2f":
        raise ValueError("Task sample differs from Table S3")
    return dict(source=digest(ROOT/"src/MANIFEST.json"), table_s3_sha256=checksum,
                sampled=sum(map(len, ids.values())), full=sum(protocol.COUNTS.values()),
                modules={k: find_spec(k) is not None for k in ("torch", "sam2", "transformers")})


def version():
    verify_bundle(ROOT/"src")
    return dict(source=digest(ROOT/"src/MANIFEST.json"), cli=digest(__file__))


def identity(row):
    return f'{row["map_name"]}/{int(row["episode_id"])}'


def prepare(args):
    check()
    episodes = list(protocol.tasks(args.valset, args.subset))
    prompts = read(args.prompts) if args.prompts else PROMPTS
    Qwen("", prompts=prompts)  # Validate all five templates without opening a socket.
    extents = read(args.extents) if args.extents else {}
    for t in episodes:
        public = protocol.public_target(t)
        if args.extents and str(public["size"]) not in extents:
            raise ValueError("Missing public size in metric extent table")
    plan = dict(protocol="sopan-language-20m-v1", version=version(), split=args.subset,
                dataset=str(args.valset.resolve()), tasks={identity(t): hash_value(t) for t in episodes},
                templates="supplied" if args.prompts else "reworded",
                prompt_hash=hash_value(prompts), extents=extents)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"plan.json", plan)
    save(args.output/"prompts.json", prompts)
    return dict(tasks=len(episodes), templates=plan["templates"], output=str(args.output))


def runtime(args, prompts):
    parts = urlsplit(args.base_url)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
            or parts.query or parts.fragment):
        raise ValueError("Use a model base URL without credentials or query parameters")
    if parts.scheme != "https" and parts.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Use HTTPS for a remote model service")
    signature = dict(model="qwen3.8-flash", service=args.base_url, prompt_hash=hash_value(prompts),
                     radio_hub=file_hash(args.radio_repo/"hubconf.py"),
                     radio_checkpoint=file_hash(args.radio_checkpoint),
                     sam_config=args.sam_config, sam_checkpoint=file_hash(args.sam_checkpoint))
    stamp = args.output/"runtime.json"
    if stamp.exists():
        if read(stamp) != signature:
            raise ValueError("Model inputs differ from the existing run")
    else:
        save(stamp, signature)
    encoder = RadioEncoder(args.radio_repo, args.radio_checkpoint, args.device)
    masker = SAMMasker(args.sam_config, args.sam_checkpoint, args.device)
    return encoder, masker


def run(args):
    plan, prompts = read(args.output/"plan.json"), read(args.output/"prompts.json")
    if (plan["protocol"] != "sopan-language-20m-v1" or plan["version"] != version()
            or plan["prompt_hash"] != hash_value(prompts)):
        raise ValueError("Source or prompt mismatch. Prepare a new output.")
    selected = [t for t in protocol.tasks(Path(plan["dataset"]), plan["split"])
                if t["map_name"] == args.scene
                and (args.episode is None or int(t["episode_id"]) == args.episode)]
    if not selected:
        raise ValueError("Episode not in prepared split")
    todo = []
    for t in selected:
        if plan["tasks"][identity(t)] != hash_value(t):
            raise ValueError("Task differs from prepared input")
        path = args.output/identity(t)
        if not (path/"result.json").is_file():
            if path.exists():
                raise ValueError("Partial episode exists. Preserve it and prepare a new output.")
            todo.append(t)
    if not todo:
        return dict(completed=0, already_complete=len(selected))
    encoder, masker = runtime(args, prompts)
    vlm = Qwen(args.base_url, os.environ.get("SOPAN_API_KEY", ""), prompts)
    world = AirSimWorld(args.host, args.port, args.vehicle)
    try:
        for task in todo:
            extent = float(plan["extents"].get(str(task["size"]), 0.))
            protocol.run_episode(task, world, encoder, masker, vlm, args.output/identity(task), extent)
    finally:
        world.close()
    return dict(completed=len(todo), already_complete=len(selected)-len(todo))


def summary(output):
    plan = read(output/"plan.json")
    rows = []
    for key in plan["tasks"]:
        path = output/key/"result.json"
        if path.exists():
            row = read(path)
            if key != f'{row["scene"]}/{row["episode_id"]}':
                raise ValueError("Result identity mismatch")
            rows.append(row)
    result = dict(protocol=plan["protocol"], split=plan["split"], templates=plan["templates"],
                  completed=len(rows), expected=len(plan["tasks"]), status=Counter(r["status"] for r in rows))
    if len(rows) == len(plan["tasks"]) and rows:
        result.update({name: (100*sum(r[key] for r in rows)/len(rows)
                              if all(r[key] is not None for r in rows) else None) for name, key in
                       [("SR", "success"), ("OSR", "oracle_success"), ("SPL", "spl")]})
        result.update(NE_m=sum(r["ne_m"] for r in rows)/len(rows))
    return result


def run_flags(p):
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scene", choices=list(protocol.COUNTS), required=True)
    p.add_argument("--episode", type=int, help="original episode number, otherwise all in the scene")
    p.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint ending in /v1")
    p.add_argument("--radio-repo", type=Path, required=True)
    p.add_argument("--radio-checkpoint", type=Path, required=True)
    p.add_argument("--sam-config", required=True)
    p.add_argument("--sam-checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30100)
    p.add_argument("--vehicle", default="Drone_1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("sample")
    p = sub.add_parser("replay")
    p.add_argument("episode", type=Path)
    p.add_argument("--limit", type=int)
    p = sub.add_parser("prepare")
    p.add_argument("--valset", type=Path, required=True)
    p.add_argument("--subset", choices=["full", "s3"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--extents", type=Path, help="public size string to metric extent JSON")
    templates = p.add_mutually_exclusive_group(required=True)
    templates.add_argument("--prompts", type=Path, help="five local Appendix 11 templates as JSON")
    templates.add_argument("--reworded-prompts", action="store_true", help="explicit non-verbatim run")
    run_flags(sub.add_parser("run"))
    sub.add_parser("summary").add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "replay":
        for row in protocol.replay(args.episode, args.limit):
            print(json.dumps(row, allow_nan=False), flush=True)
        return
    result = {"check": check, "sample": protocol.sample_ids, "prepare": lambda: prepare(args),
              "run": lambda: run(args), "summary": lambda: summary(args.output)}[args.command]()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
