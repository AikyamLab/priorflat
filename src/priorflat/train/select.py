from priorflat import paths


def epoch(log: list) -> int:
    # the first epoch whose p(remembered value) is within the tolerance of chance (relative), else the closest one
    gap = [abs(h["val_p_memory"] / h["val_chance"] - 1) for h in log]
    within = [i for i, g in enumerate(gap) if g <= paths.PAPER["train"]["tolerance"]]
    return log[within[0] if within else gap.index(min(gap))]["epoch"]
