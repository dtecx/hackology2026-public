# Model Weights

Competition-trained weights are intentionally not included in this public repository because they were trained on a dataset that is not redistributable.

For a quick public demo, `predict.py` can fall back to `yolo11n.pt` from Ultralytics. For your own model, put a checkpoint outside git and run:

```bash
SHELFSIGHT_MODEL=/path/to/best.pt SHELFSIGHT_TAXONOMY=/path/to/taxonomy.json \
uv run python predict.py --input /path/to/images --output predictions.json
```

The `.gitignore` blocks `*.pt` files by default.
