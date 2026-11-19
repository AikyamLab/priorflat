from priorflat.benchmarks import image


def answers(vlm, items, spec: dict, batch: int) -> list[str]:
    # greedy free-text answers to every item of a test set (its BENCHMARKS or GENERAL entry): batched generate(),
    # or one question at a time
    if not spec["batched"]:
        return [vlm.respond(r.prompt, image(r.image), spec["max_new"]) for r in items.itertuples()]
    out = []
    for k in range(0, len(items), batch):
        rows = items.iloc[k:k + batch]
        out += vlm.generate(list(rows.prompt), [image(c) for c in rows.image], spec["max_new"])
    return out
