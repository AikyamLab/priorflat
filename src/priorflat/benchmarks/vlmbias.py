from pathlib import Path

import pandas as pd

from priorflat import paths
from priorflat.benchmarks import read

PIXELS = (384, 768, 1152)
ORIGINAL_TOPIC = {"animal": "Animals", "cars": "Logos", "shoes": "Logos", "flags": "Flags",
                  "Chess Pieces": "Chess Pieces", "Xiangqi Pieces": "Chess Pieces", "Chess Grid": "Game Boards",
                  "Go Grid": "Game Boards", "Sudoku Grid": "Game Boards", "Xiangqi Grid": "Game Boards"}
LEGS_Q1 = "How many legs does this animal have? Answer with a number in curly brackets, e.g., {9}."
CALIBRATION_SUBSET = {"Bird Add Legs": "Birds", "Mammal Add Legs": "Mammals", "Car Logos": "Logos",
                      "Shoe Logos": "Logos", "Flags 2D Stars": "Flags", "Flags 2D Stripes": "Flags"}


def counterfactuals(images: bool = True) -> pd.DataFrame:
    m = read("vlmbias/main-*.parquet", images)
    m = m[m.pixel.isin(PIXELS)]
    legs = {"4": "Mammal Add Legs", "2": "Bird Add Legs"}
    sub = [legs[b] if s == "Animal Add Legs" else s for s, b in zip(m.sub_topic, m.expected_bias.astype(str))]
    return pd.DataFrame({"row_id": m.ID, "topic": m.topic, "subset": sub, "set": "counterfactual",
                         "question": m.type_of_question, "prompt": m.prompt, "gt": m.ground_truth.astype(str),
                         "bias": m.expected_bias.astype(str), "pixel": m.pixel.astype(str), "image": m.image})


def originals(images: bool = True) -> pd.DataFrame:
    # the counting questions on the unedited images, at the stored image size
    o = read("vlmbias/original-*.parquet", images)
    o = o[o.ground_truth.astype(str).str.fullmatch(r"\d+")]
    o = o[o.sub_topic.isin(ORIGINAL_TOPIC)]
    return pd.DataFrame({"row_id": o.ID + "|" + o.image_path.map(lambda p: Path(p).stem),
                         "topic": o.sub_topic.map(ORIGINAL_TOPIC), "subset": o.sub_topic, "set": "original",
                         "question": o.type_of_question, "prompt": o.prompt, "gt": o.ground_truth.astype(str),
                         "bias": "", "pixel": "", "image": o.image})


def items(images: bool = True) -> pd.DataFrame:
    return pd.concat([counterfactuals(images), originals(images)], ignore_index=True)


def candidates(topic: str) -> list[str]:
    # the answers the cut curve scores: legs 0-9 for animals, 0-99 for the other topics
    return [str(n) for n in range(10 if topic == "Animals" else 100)]


def calibration() -> pd.DataFrame:
    # the originals under Q1 whose cut curves give the KR region; animals get the legs question
    o = originals()
    a = o[o.subset == "animal"]
    animals = a.assign(row_id=a.row_id + "|Q1", question="Q1", prompt=LEGS_Q1,
                       subset=a["gt"].map({"2": "Birds", "4": "Mammals"}))
    # every counting original of Logos and Flags; their dataset prompts have the Q1 form
    rest = o[o.topic.isin(["Logos", "Flags"])].assign(question="Q1", subset=lambda d: d.topic)
    c = pd.concat([animals, rest], ignore_index=True)
    return c[c.subset.isin(paths.PAPER["kr"]["subsets"])].reset_index(drop=True)


def counterfactual_calibration(images: bool = True) -> pd.DataFrame:
    # the counterfactuals of the calibration subsets under Q1 (Fig. kr-cf); bias is the remembered count
    c = counterfactuals(images)
    c = c[c.question == "Q1"].assign(subset=lambda d: d.subset.map(CALIBRATION_SUBSET))
    return c[c.subset.isin(paths.PAPER["kr"]["subsets"])].reset_index(drop=True)
