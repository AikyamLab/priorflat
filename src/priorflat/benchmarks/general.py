import ast
import random
import re
from unittest import mock

import numpy as np
import pandas as pd
from lmms_eval.api.metrics import anls
from lmms_eval.tasks.infovqa.utils import infovqa_doc_to_text
from lmms_eval.tasks.mmmu import utils as mu
from lmms_eval.tasks.realworldqa.utils import realworldqa_doc_to_text, realworldqa_process_results

from priorflat.benchmarks import read

SHORT = "Answer the question using a single word or phrase."
MMMU_MC = "Answer with the option's letter from the given choices directly."


def mmmu_images(doc: dict, prompt: str) -> list:
    # the image cells in lmms-eval's order: the sorted <image k> tags of the question and the options
    tags = {t.strip("<>").replace(" ", "_") for t in re.findall(r"<image \d+>", prompt)}
    return [doc[t] for t in sorted(tags)]


def mmmu(images: bool = True) -> pd.DataFrame:
    # 900 validation questions of 30 subjects, 1-5 images each; the prompt keeps the <image k> tags
    d = read("mmmu/*/validation-*.parquet", images)
    docs = d.to_dict("records")
    prompts = [mu.construct_prompt(r, MMMU_MC, SHORT) for r in docs]
    return d.assign(row_id=d.id, prompt=prompts, image=[mmmu_images(r, p) for r, p in zip(docs, prompts)])


def realworldqa(images: bool = True) -> pd.DataFrame:
    # 765 questions, one image each; some questions repeat, so the row number is the id
    d = read("realworldqa/test-*.parquet", images)
    return d.assign(row_id=[f"realworldqa_{i}" for i in range(len(d))],
                    prompt=[realworldqa_doc_to_text({"question": q}) for q in d.question])


def infovqa(images: bool = True) -> pd.DataFrame:
    # 2,801 validation questions, one infographic each
    d = read("infovqa/validation-*.parquet", images, skip=("ocr",))
    kw = {"pre_prompt": "", "post_prompt": "\n" + SHORT}
    return d.assign(row_id=d.questionId, prompt=[infovqa_doc_to_text({"question": q}, kw) for q in d.question])


# per general benchmark: the item loader and the answer length, one question at a time; 512 new tokens is longer
# than lmms-eval's limits (RealWorldQA 16, InfoVQA 32), so answers are not cut
GENERAL = {name: dict(items=items, max_new=512, batched=False)
           for name, items in {"mmmu": mmmu, "realworldqa": realworldqa, "infovqa": infovqa}.items()}


def load(name: str, images: bool = True) -> pd.DataFrame:
    return GENERAL[name]["items"](images)


def mmmu_ok(r, text: str) -> bool:
    if r.question_type == "open":
        gold = ast.literal_eval(r.answer) if r.answer.startswith("[") else r.answer
        return mu.eval_open(gold, mu.parse_open_response(text))
    index2ans, choices = mu.get_multi_choice_info(ast.literal_eval(r.options))
    return mu.eval_multi_choice(r.answer, mu.parse_multi_choice_response(text, choices, index2ans))


def scores(name: str, d: pd.DataFrame, text) -> np.ndarray:
    # per question: MMMU correct (0/1), RealWorldQA exact match (0/1), InfoVQA ANLS
    text = list(text)
    if name == "realworldqa":
        s = [realworldqa_process_results({"answer": g}, [t])["exact_match"] for g, t in zip(d.answer, text)]
    elif name == "infovqa":
        s = [anls(list(g), [t])["anls"] for g, t in zip(d.answers, text)]
    else:
        rng = random.Random(0)  # the official parser picks a random option when an answer names none
        with mock.patch.object(random, "choice", rng.choice):
            s = [mmmu_ok(r, t) for r, t in zip(d.itertuples(), text)]
    return np.array(s, float)
