# Legacy v1 checkpoints

`run-a-v1.npz` was written by an older engine build. It stores only the
parameter vector, the optimizer step and one epsilon number; the companion
JSON (`run-a-v1.json`) records the run configuration that produced it.

`variants/` holds deliberately broken copies used to check that a bad file is
rejected without touching live state:

| file | defect |
|---|---|
| `truncated-v1.npz` | archive cut in half (no companion) |
| `conflict-v1.npz` | archive `extra.sigma=0.1` contradicts companion `sigma=0.9` |
| `badversion-v1.npz` | archive says `version: 3` |

Migrating a good file:

```sh
python3 -m dptrain migrate --legacy legacy/run-a-v1.npz \
    --out /tmp/run-a-v2.npz --n 512 --classes 16 --dim 8
```

or from Python:

```python
from dptrain.state import migrate_file
state = migrate_file("legacy/run-a-v1.npz", "/tmp/run-a-v2.npz",
                     dataset_n=512,
                     model={"classes": 16, "dim": 8, "n": 512})
```

Migration restores the parameters and step exactly. Momentum is absent in v1,
so it is *defined* as zeros and recorded as such (`momentum_available: false`).
The ledger is rebuilt from the sampler replay; the reported epsilon is the
maximum of the legacy spent value, the recorded-configuration recomputation and
the per-step replay, so it can never drop below what the old run spent.
