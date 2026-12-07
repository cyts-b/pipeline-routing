# User-defined cost model example

The complete example of [docs/cost_models.md](../../docs/cost_models.md): a terrain-scaled
power-law edge cost (`my_costs.py`), its configuration (`model.toml`) and a five-node
candidate graph with a `terrain` edge attribute (`graph.json`). From the repository root:

```bash
uv run pipeline-routing optimise examples/custom_cost_model/graph.json \
    --config examples/custom_cost_model/model.toml --out outputs/custom_cost_model
```

Expected result: 558 872 610 EUR, 111 km built (A, B, J, C all connected through the
junction J). `my_costs.py` also defines `power_law`, used for figure 15 of the
[figure gallery](../../docs/figure_gallery.md#user-defined-cost-models).
