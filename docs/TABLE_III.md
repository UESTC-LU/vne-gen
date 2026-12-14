# Small offline instances (Section VI-H, Table III)

The published comparison needs the original inputs and the same generator checkpoint used in the other experiments. A seed alone cannot identify the instance when the sampler, graph, capacities or order of random draws change. This repository does not supply historical inputs. Do not combine revenues from one set of instances with reference optima from another.

## Evaluate saved inputs

Store the seven files `seed_2014.json` through `seed_2020.json` in a directory, preserving each original graph, capacity array, request order, demand array and edge order. The script loads exactly the requested seeds with no fallback. The default dimensions are eight substrate nodes and eight requests of two to four nodes each.

```bash
python scripts/eval_optimality.py --instances-dir data/table_iii \
    --reference-only --out results/table_iii_reference.json
python scripts/eval_optimality.py --instances-dir data/table_iii \
    --sources vne_gen --checkpoint runs/paper/vne_gen.pt --out results/table_iii.json
```

A JSON file contains a numeric `seed`, one `substrate` as returned by `Substrate.to_dict()`, and a `requests` array in `Request.to_dict()` order. Omit arrival and departure fields for static VNE. All node rows use CPU, GPU and RAM in this order. Node labels are zero-based. The link vectors follow their respective edge arrays. Request IDs must be unique nonnegative integers. For existing instances already represented by these Python classes, write each file once with the following snippet.

```python
import json
from pathlib import Path
from vne_gen.eval.instances import instance_data

directory = Path("data/table_iii")
directory.mkdir(parents=True, exist_ok=True)
with (directory / f"seed_{seed}.json").open("x", encoding="utf-8") as out:
    json.dump(instance_data(seed, substrate, requests), out, allow_nan=False)
```

Each reference and source row includes the SHA-256 fingerprint of the normalized static input. The output saves the admitted requests and mappings. The `provided` label only indicates user-supplied input. Establish provenance from the experiment archive separately.

## Check the reference

The default `--reference-method joint` solves the joint admission, injective placement and unsplittable routing MILP. Feasible mappings are checked against the residual capacity after every other previously admitted request. The certificate is a feasible full admission reaching the sum of all revenues or a feasible solution matching the full MILP bound.

For an independent check of the admission decisions, use `--reference-method subsets`. This method sorts nonempty subsets by the integer numerator of Eq. (1), fixes each selected request to admitted and solves for feasibility. The output records all higher-revenue subsets excluded by infeasibility. The first feasible subset certifies the optimum. This exponential option is limited to 12 requests and shares the same placement and routing constraints as the joint method.

The reference time budget applies per instance. An unresolved solve stops evaluation before any gap is reported for that reference. Equation (13) requires a positive optimum. The selector's time limit is independent of certification of the full-space optimum.

## Test the implementation with synthetic inputs

```bash
python scripts/eval_optimality.py --reference-only --export-instances runs/synthetic_inputs \
    --out results/synthetic_joint.json
python scripts/eval_optimality.py --reference-only --instances-dir runs/synthetic_inputs \
    --reference-method subsets --out results/synthetic_subsets.json
```

The first command samples new instances and refuses to overwrite existing input files. Their `synthetic` origin is retained on reload. Both reference methods should agree on each fingerprint and optimal revenue. Use these data to test code or report a new experiment, separately from the historical table.
