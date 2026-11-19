import pandas as pd

from priorflat.benchmarks import read


def items(images: bool = True) -> pd.DataFrame:
    # 1,506 yes/no questions on counter-common-sense images; no original images
    d = read("phd_ccs/test-*.parquet", images)
    return d.assign(row_id=d.question_id, prompt=d.question + " Answer yes or no.", gt=d.answer, bias="",
                    set="counterfactual")
