# Data (not included)

The photos and clinical records are patient data, so they are not in this repository.
Place them here before training:

| Path | What it is |
|---|---|
| `data/images/<ICD code>/<img_id>` | Contents of `dermatonet2026.zip` (folders `C43`, `C44-BCC`, `C44-SCC`, `D22`, `L57.0`, `L82`) |
| `data/metadata.csv` | DermatoNet2026 metadata, 1,719 rows, 72 columns |
| `data/clinical_text_english.csv` | English version of `clinical_history`, `specialist_notes`, `suggested_conduct`, in the same row order as `metadata.csv` |
| `data/pad_ufes/` | Optional second dataset, [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2): `metadata.csv` and the photo folders `imgs_part_1` to `imgs_part_3` |

To keep them elsewhere, set `DERMATONET_DATA=/path/to/folder`.
