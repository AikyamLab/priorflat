import numpy as np
import pandas as pd

from priorflat.benchmarks import image
from priorflat.benchmarks.vlmbias import candidates
from priorflat.kr.cut import Cut, candidate_tokens


def scores(vlm, r) -> np.ndarray:
    # [L, candidate] summed log-probability of each candidate when the text after the image may attend to the
    # image only in layers 0..L, for L = -1 (never) .. n_layers - 1 (every layer)
    cut, n = Cut(vlm, r.prompt, image(r.image)), len(vlm.layers)
    text = vlm.tokenizer.decode(cut.suffix[0])
    tokens, real = candidate_tokens(vlm.tokenizer, text, candidates(r.topic), cut.suffix)
    return np.stack([cut.logp(tokens, real, range(last + 1, n)).sum(1).numpy() for last in range(-1, n)])


def answers(items: pd.DataFrame, s: list) -> pd.DataFrame:
    # the candidate with the highest score, per item and L
    a = [np.array(candidates(t))[x.argmax(1)] for t, x in zip(items.topic, s)]
    return pd.DataFrame(a, index=items.row_id, columns=range(-1, len(a[0]) - 1))


def shares(answers: pd.DataFrame, gt: pd.Series, bias: pd.Series | None = None) -> pd.DataFrame:
    # g(L), t(L): % of the kept originals that give the ground truth and the prompt-only answer (L = -1);
    # an original is kept when its prompt-only answer is wrong. answers, gt and bias are indexed by row_id.
    # bias (counterfactuals, the remembered count): also drop the items whose prompt-only answer is it; add its %
    keep = answers[-1] != gt
    if bias is not None:
        keep &= answers[-1] != bias
    a, y = answers[keep], gt[keep]
    shares = pd.DataFrame({"g": 100 * a.eq(y, axis=0).mean(), "t": 100 * a.eq(a[-1], axis=0).mean()})
    if bias is not None:
        shares["remembered"] = 100 * a.eq(bias[keep], axis=0).mean()
    return shares.rename_axis("layer").assign(kept=int(keep.sum()))
