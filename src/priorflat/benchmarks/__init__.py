import io

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from priorflat import paths


def image(cell):
    # a parquet image cell ({"bytes": ...}) as an RGB image at its stored size; a list of cells (MMMU) as a list
    if isinstance(cell, list):
        return [image(c) for c in cell]
    return Image.open(io.BytesIO(cell["bytes"] if isinstance(cell, dict) else cell)).convert("RGB")


def read(pattern: str, images: bool = True, skip=()) -> pd.DataFrame:
    # the parquet files of a test set; images=False: the image columns are None; skip: columns not read
    files = sorted(map(str, (paths.DATA / "benchmarks").glob(pattern)))
    if not files:
        raise FileNotFoundError(f"no data/benchmarks/{pattern}; see data/README.md")
    if images and not skip:
        return pd.read_parquet(files)
    schema = pq.read_schema(files[0])
    pics = [] if images else [f.name for f in schema
                              if pa.types.is_struct(f.type) and f.type.get_field_index("bytes") >= 0]
    d = pd.read_parquet(files, columns=[n for n in schema.names if n not in pics and n not in skip])
    return d.assign(**{c: None for c in pics})


from priorflat.benchmarks import phd_ccs, vcf, vilp, vlmbias  # noqa: E402

# per test set, in the main table's column order: the item loader, the answer length, batched decoding, the table
# label, and the name of the column on the original images (None: no original images)
BENCHMARKS = {
    "vlmbias": dict(items=vlmbias.items, max_new=512, batched=False, label="VLMBias", orig="Orig"),
    "vilp": dict(items=vilp.items, max_new=10, batched=True, label="ViLP-P", orig="Prior"),
    "vcf_color": dict(items=vcf.color_items, max_new=48, batched=True, label="VCF color", orig="Orig"),
    "vcf_size": dict(items=vcf.size_items, max_new=48, batched=True, label="VCF size", orig="Orig"),
    "phd_ccs": dict(items=phd_ccs.items, max_new=512, batched=False, label="PhD-ccs", orig=None),
}


def load(name: str, images: bool = True):
    # the items of one test set: row_id, set (counterfactual / original), prompt, image, and the scorer's fields
    return BENCHMARKS[name]["items"](images)
