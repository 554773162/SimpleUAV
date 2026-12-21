"""Image-only transfer experiment. Metrics stay separate from SOPAN Table 1."""
import argparse
import json
import os
from pathlib import Path

import sopan as baseline
from portable_experiments.core import digest, read, save
from lightning_vln.adapters.uavon import image_goal, sopan, sopan_motion
from lightning_vln.core.simulator import AirSimWorld
from lightning_vln.core.sopan.reference import IMAGE_PROMPTS, IMAGE_TARGET, ImagePolicy, ImageQwen

PROTOCOL = "sopan-image-transfer-5m-v1"


def version():
    return {**baseline.version(), "image_cli": digest(__file__)}


def rows(dataset, scene):
    """Only read the original Image-Goal fields. Keep the score point out of policy."""
    for raw in image_goal.tasks({"dataset": str(dataset), "scene": scene}):
        number = int(raw["episode_id"])
        if str(number) != raw["episode_id"] or number < 0:
            raise ValueError("Use the original numeric episode id for pairing")
        yield dict(map_name=scene, episode_id=number, goal_image=raw["goal_image"],
                   start_pose=dict(start_position=raw["position"].tolist(),
                                   start_quaternionr=raw["quaternion"].tolist()),
                   pose=raw["pose"], info=raw["info"])


def fingerprint(row):
    return baseline.hash_value([row, digest(row["goal_image"])])


def prepare(args):
    baseline.check()
    tasks = {baseline.identity(t): fingerprint(t) for t in rows(args.dataset, args.scene)}
    plan = dict(protocol=PROTOCOL, version=version(), dataset=str(args.dataset.resolve()),
                scene=args.scene, split="image", templates="image-adaptation",
                prompt_hash=baseline.hash_value(IMAGE_PROMPTS), tasks=tasks)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"plan.json", plan)
    return dict(tasks=len(tasks), protocol=PROTOCOL, output=str(args.output))


def run(args):
    plan = read(args.output/"plan.json")
    if (plan["protocol"] != PROTOCOL or plan["version"] != version() or plan["scene"] != args.scene
            or plan["prompt_hash"] != baseline.hash_value(IMAGE_PROMPTS)):
        raise ValueError("Image task contract mismatch")
    current = list(rows(Path(plan["dataset"]), args.scene))
    if {baseline.identity(t): fingerprint(t) for t in current} != plan["tasks"]:
        raise ValueError("Image-Goal dataset or reference changed after preparation")
    selected = [t for t in current if args.episode is None or args.episode == t["episode_id"]]
    if not selected:
        raise ValueError("Unknown episode")
    todo = [t for t in selected if not (args.output/baseline.identity(t)/"result.json").exists()]
    if not todo:
        return dict(completed=0, already_complete=len(selected))
    if any((args.output/baseline.identity(t)).exists() for t in todo):
        raise ValueError("Refusing to overwrite an incomplete image episode")
    encoder, masker = baseline.runtime(args, IMAGE_PROMPTS)
    world = AirSimWorld(args.host, args.port, args.vehicle)
    try:
        for task in todo:
            reference = Path(task["goal_image"]).read_bytes()
            vlm = ImageQwen(args.base_url, os.environ.get("SOPAN_API_KEY", ""), reference)
            policy = ImagePolicy(encoder, masker, vlm, sopan_motion)
            sopan.execute_episode(task, world, policy, args.output/baseline.identity(task),
                                  threshold=image_goal.DISTANCE)
    finally:
        world.close()
    return dict(completed=len(todo), already_complete=len(selected)-len(todo))


def compare(language, image):
    """Pair only like-for-like cases. No performance delta across unequal radii."""
    import numpy as np
    a, b = read(language/"plan.json"), read(image/"plan.json")
    if a["protocol"] != "sopan-language-20m-v1" or b["protocol"] != PROTOCOL:
        raise ValueError("Invalid source protocols")
    ra, rb = read(language/"runtime.json"), read(image/"runtime.json")
    if any(ra[key] != rb[key] for key in ("model", "service", "radio_hub", "radio_checkpoint",
                                         "sam_config", "sam_checkpoint")):
        raise ValueError("Models do not match")
    lang = {baseline.identity(t): t for t in sopan.tasks(Path(a["dataset"]), a["split"])}
    source = {baseline.identity(t): t for t in rows(Path(b["dataset"]), b["scene"])}
    if {key: fingerprint(t) for key, t in source.items()} != b["tasks"]:
        raise ValueError("Image task provenance mismatch")
    paired, excluded = [], {}
    for key, task in source.items():
        other = lang.get(key)
        if other is None:
            excluded[key] = "not_in_language_split"
            continue
        if a["tasks"].get(key) != baseline.hash_value(other):
            raise ValueError("Language task provenance mismatch")
        starts = [task["start_pose"], other["start_pose"]]
        if any(not np.allclose(starts[0][k], starts[1][k], rtol=0, atol=1e-6) for k in starts[0]):
            excluded[key] = "different_start"
            continue
        target = np.array(other["pose"]).reshape(-1, 3)
        if len(target) != 1 or not np.allclose(target, task["pose"], rtol=0, atol=1e-6):
            excluded[key] = "different_or_ambiguous_target"
            continue
        results = [directory/key/"result.json" for directory in (language, image)]
        if not all(path.is_file() for path in results):
            excluded[key] = "incomplete"
            continue
        original, transfer = map(read, results)
        if any(f'{r["scene"]}/{r["episode_id"]}' != key for r in (original, transfer)):
            raise ValueError("Result identity mismatch")
        paired.append(dict(episode=key, language_20m=original, image_5m=transfer))
    return dict(paired=paired, excluded=excluded, counts=dict(paired=len(paired), total=len(source)))


def audit(episode, reference):
    """Check actual request pixels before transport on an archived four-view episode."""
    from base64 import b64decode
    from io import BytesIO
    import numpy as np
    from PIL import Image
    from lightning_vln.core.observations import load_observation, observation_steps
    from lightning_vln.core.types import Observation, VIEWS

    class Inspected(Exception):
        pass

    class Offline(ImageQwen):
        def _send(self, request, timeout):
            messages = json.loads(request.data)["messages"]
            content = messages[1]["content"]
            if json.loads(content[0]["text"]) != {}:
                raise ValueError("Unexpected target text in proposal")
            pngs = [b64decode(item["image_url"]["url"].split(",")[1], validate=True)
                    for item in content if item["type"] == "image_url"]
            if len(pngs) != 2 or pngs[0] != self.reference_png:
                raise ValueError("Unexpected proposal image count or order")
            with Image.open(BytesIO(pngs[0])) as ref:
                if ref.getexif():
                    raise ValueError("Reference metadata in request")
            with Image.open(BytesIO(pngs[1])) as current, Image.open(BytesIO(self.expected)) as original:
                if not np.array_equal(np.asarray(current), np.asarray(original.convert("RGB"))):
                    raise ValueError("Changed camera pixels")
            raise Inspected

    model = Offline("https://offline.invalid/v1", "", reference.read_bytes())
    with (episode/"trajectory.jsonl").open() as stream:
        poses = {r["iteration"]: r["position_ned_m"] for r in map(json.loads, stream)
                 if r["event"] == "decision_observation"}
    steps = observation_steps(episode)
    if not steps:
        raise ValueError("No recorded observations")
    count = 0
    for step in steps:
        obs = load_observation(episode, step, poses[step])
        for camera in VIEWS:
            view = obs.views[camera]
            model.expected = view.rgb
            try:
                model.propose(IMAGE_TARGET, Observation(obs.position, {camera: view}))
            except Inspected:
                count += 1
            else:
                raise ValueError("Missing proposal request")
    return dict(captures=len(steps), checked_image_pairs=count, model_calls=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit")
    p.add_argument("episode", type=Path)
    p.add_argument("--reference", type=Path, required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scene", choices=list(sopan.COUNTS), required=True)
    p.add_argument("--dataset", type=Path, required=True)
    baseline.run_flags(sub.add_parser("run"))
    p = sub.add_parser("compare")
    p.add_argument("--language", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    result = {"audit": lambda: audit(args.episode, args.reference),
              "prepare": lambda: prepare(args), "run": lambda: run(args),
              "compare": lambda: compare(args.language, args.image)}[args.command]()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
