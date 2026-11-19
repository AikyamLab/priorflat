# Data

## PriorFlat training data (`priorflat/`)

The paper trains every PriorFlat adapter on **`priorflat/shape_material.json`**. The file holds 160 written facts, 80 about the shape and 80 about the material of everyday objects (144 for training, 16 held out), and 480 text-only training samples, three per fact:

| `kind` | Prompt | Target |
|---|---|---|
| `conflict` | the typical fact, a changed fact, a reason for the change, and the question | the changed value |
| `consistent` | the fact as evidence, and the question | the stated value |
| `no_evidence` | the question alone | `UNIFORM`: a uniform distribution over the attribute's values after the prefill (for example "The chalkboard is") |

No fact names an object that occurs in a test question of VLMBias, ViLP-P, Visual CounterFact or PhD-ccs.

Each file has the keys `values` (the values of each attribute, which define the uniform target), `prefill`, `facts` (`train`, `val`) and `samples`. Every sample has a `split` field.

### Earlier versions (`priorflat/archive/`)

The archive keeps the earlier versions of the training data. **The paper does not train on any of them.** Each file is named after the folder that held it during development.

| File | Attributes | Note |
|---|---|---|
| `structured_color_shape_material_count.json` | color, shape, material, count | first structured version |
| `structured_disjoint_color_shape_material_count.json` | color, shape, material, count | as above, with the facts whose object occurs in a test set replaced |
| `structured_disjoint_shape_material_count.json` | shape, material, count | the disjoint version without color |
| `structured_plain_color_shape_material_count.json` | color, shape, material, count | conflict samples without the typical fact and the reason |
| `shared.json`, `shared_nocolor.json`, `shared_shape_material.json` | see file | earlier label-balanced versions with unstructured conflict samples |
| `qwen.json`, `internvl-8b-hf.json`, `gemma4-12b.json` | color, shape, material, size | per-model facts with the base model's answer (`known`). These files have no samples. |
| `sources/` | | the object lists from which the facts were drawn |

## Test sets (`benchmarks/`)

The loaders in `src/priorflat/benchmarks/` read every test set from a local folder under `benchmarks/`. The files are not part of the repository. Place them as follows.

| Folder | Files | Dataset | Size |
|---|---|---|---|
| `vlmbias/` | `main-0.parquet`, `main-1.parquet`, `original-0.parquet` | VLMBias: the `main` split (counterfactual images) and the `original` split | 2,784 questions on counterfactual images (7 topics, 3 image sizes, 2 questions) and 163 counting questions on original images |
| `vcf/` | `color.parquet`, `size.parquet` | Visual CounterFact: the `color` and `size` parts | color: 493 objects x 2 images; size: 727 objects x 2 images |
| `vilp/` | `test.parquet`, `eval_utils.py` | ViLP-P: the test split, and the scorer `eval_utils.py` of the ViLP authors | 300 questions x 3 images |
| `phd_ccs/` | `test-0.parquet`, `test-1.parquet` | PhD: the counter-common-sense (ccs) subset | 1,506 yes/no questions |
| `mmmu/` | `<Subject>/validation-00000-of-00001.parquet`, one folder per subject (30) | MMMU: the validation split | 900 questions, 1 to 5 images each |
| `realworldqa/` | `test-00000-of-00002.parquet`, `test-00001-of-00002.parquet` | RealWorldQA: the test split | 765 questions |
| `infovqa/` | `validation-0000{0..3}-of-00004.parquet` | InfographicVQA: the validation split (the test split has no answers) | 2,801 questions |

The first four folders hold the test sets of the main table, and the last three hold the general benchmarks. ViLP-P is scored with the ViLP authors' `eval_utils.py` without changes. Their code has no license, so we do not redistribute the file.
