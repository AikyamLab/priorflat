import json

from priorflat import paths


def load(name: str) -> dict:
    # data/priorflat/<name>.json: attribute values, prefills, facts and training samples
    return json.loads((paths.DATA / "priorflat" / f"{name}.json").read_text())


def samples(data: dict, split: str) -> list[dict]:
    return [s for s in data["samples"] if s["split"] == split]
