"""Checkpoint persistence and legacy (v1) migration.

Two on-disk formats exist:

``v1`` (legacy)
    Written by the old engine and by :func:`save`.  It stores only the
    parameter vector, the optimizer step and the epsilon the old accountant
    reported.  No momentum, no sampler state and no per-step ledger live in the
    file; the companion JSON next to it records q, sigma and delta.

``v2`` (full state)
    Written by :func:`save_state`.  It stores parameters, momentum, optimizer
    counters, sampler RNG/permutation state, the complete accountant snapshot
    and the ledger.  Loading restores an executable snapshot, so a resumed run
    is numerically identical to a run that never stopped.

Migration is explicit and transactional:

* v1 restores parameters and the step number;
* missing momentum is *defined* to be zero and that fact is recorded in the
  checkpoint (``momentum_available`` / ``momentum_semantics``).  With
  ``beta == 0`` momentum does not influence later updates, so the continuation
  is exact; with ``beta > 0`` the zeros are an explicit, auditable assumption
  rather than a silent reset;
* the ledger is rebuilt so the reported epsilon is never below the epsilon the
  legacy run had already spent and never below what the recorded configuration
  charges for the recorded steps;
* every field of the legacy archive and its companion JSON is validated before
  anything is returned.  A mismatched version, a truncated archive or a field
  conflict raises :class:`CheckpointError`, writes nothing and leaves the
  caller's live state untouched.
"""
import hashlib
import io
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from .account import DEFAULT_ORDERS, epsilon_fixed, epsilon_from_rdp, rdp_vector
from .plan import FixedBatchSampler

LEGACY_VERSION = 1
STATE_VERSION = 2
# Kept for callers that imported the old constant.
FORMAT_VERSION = LEGACY_VERSION

_LEGACY_ARRAYS = frozenset({"params", "meta"})
_STATE_ARRAYS = frozenset({"params", "momentum", "meta"})
# Hard budget for any checkpoint this project reads or writes (256 KiB).
MAX_CHECKPOINT_BYTES = 256 * 1024


class CheckpointError(ValueError):
    """Raised for a corrupt, truncated, incompatible or conflicting checkpoint."""


# ----------------------------------------------------------------------
# small validation helpers
# ----------------------------------------------------------------------
def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


_MISSING = object()


def _int_field(meta, key, default=_MISSING, minimum=None):
    if key not in meta:
        if default is _MISSING:
            raise CheckpointError("missing required field %r" % (key,))
        return default
    value = meta[key]
    if not _is_int(value):
        raise CheckpointError("field %r must be an integer, got %r" % (key, value))
    value = int(value)
    if minimum is not None and value < minimum:
        raise CheckpointError("field %r must be >= %d, got %d" % (key, minimum, value))
    return value


def _float_field(meta, key, default=_MISSING, minimum=None, strict_minimum=False):
    if key not in meta:
        if default is _MISSING:
            raise CheckpointError("missing required field %r" % (key,))
        return float(default)
    value = meta[key]
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CheckpointError("field %r must be a number, got %r" % (key, value))
    value = float(value)
    if not math.isfinite(value):
        raise CheckpointError("field %r must be finite, got %r" % (key, value))
    if minimum is not None:
        if strict_minimum and value <= minimum:
            raise CheckpointError("field %r must be > %r, got %r" % (key, minimum, value))
        if not strict_minimum and value < minimum:
            raise CheckpointError("field %r must be >= %r, got %r" % (key, minimum, value))
    return value


def _as_float_array(name, array, size=None):
    arr = np.asarray(array)
    if arr.dtype.kind not in "fiub":
        raise CheckpointError("array %r has unsupported dtype %r" % (name, arr.dtype))
    out = np.array(arr, dtype=np.float64, copy=True)
    if out.ndim != 1:
        raise CheckpointError("array %r must be one-dimensional" % (name,))
    if out.size == 0:
        raise CheckpointError("array %r is empty" % (name,))
    if not np.all(np.isfinite(out)):
        raise CheckpointError("array %r contains non-finite values" % (name,))
    if size is not None and out.size != size:
        raise CheckpointError("array %r has size %d, expected %d" % (name, out.size, size))
    return out


def _validate_sampler(sampler_state, dataset_n=None):
    if not isinstance(sampler_state, dict):
        raise CheckpointError("checkpoint sampler state must be an object")
    required = ("n", "batch_size", "seed", "epoch", "pos", "local", "rng", "perm")
    missing = [key for key in required if key not in sampler_state]
    if missing:
        raise CheckpointError("checkpoint sampler state is missing %r" % (missing,))
    n = _int_field(sampler_state, "n", minimum=1)
    if dataset_n is not None and int(dataset_n) > 0 and n != int(dataset_n):
        raise CheckpointError(
            "checkpoint sampler n=%d conflicts with dataset n=%d" % (n, int(dataset_n)))
    batch_size = _int_field(sampler_state, "batch_size", minimum=1)
    if batch_size > n:
        raise CheckpointError("checkpoint sampler batch_size exceeds n")
    seed = _int_field(sampler_state, "seed", minimum=0)
    epoch = _int_field(sampler_state, "epoch", minimum=-1)
    pos = _int_field(sampler_state, "pos", minimum=0)
    local = _int_field(sampler_state, "local", minimum=0)
    if pos > n:
        raise CheckpointError("checkpoint sampler pos=%d exceeds n=%d" % (pos, n))
    perm = sampler_state["perm"]
    if perm is not None:
        arr = np.asarray(perm)
        if arr.ndim != 1 or arr.size != n:
            raise CheckpointError("checkpoint sampler permutation has the wrong length")
        if not np.array_equal(np.sort(arr.astype(np.int64)), np.arange(n)):
            raise CheckpointError("checkpoint sampler permutation is not a permutation of n")
    normalized = {
        "n": n, "batch_size": batch_size, "seed": seed, "epoch": epoch,
        "pos": pos, "local": local,
        "rng": _jsonable(sampler_state["rng"]),
        "perm": None if perm is None else [int(x) for x in np.asarray(perm).tolist()],
    }
    # Round-trip through the real sampler implementation to catch bad RNG state.
    try:
        probe = FixedBatchSampler(n, batch_size, seed)
        probe.load_state(normalized)
    except (ValueError, KeyError, TypeError) as exc:
        raise CheckpointError("checkpoint sampler state is invalid: %s" % (exc,)) from exc
    return normalized


def _meta_string(array) -> str:
    arr = np.asarray(array)
    if arr.shape not in ((), (1,)):
        raise CheckpointError("checkpoint meta must be a scalar string")
    if arr.size == 0:
        raise CheckpointError("checkpoint meta is empty")
    value = arr.reshape(-1)[0]
    if isinstance(value, (bytes, np.bytes_)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CheckpointError("checkpoint meta is not valid UTF-8") from exc
    if not isinstance(value, (str, np.str_)):
        raise CheckpointError("checkpoint meta is not a string")
    return str(value)


def _json_object(text, what="checkpoint meta"):
    try:
        obj = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise CheckpointError("%s is not valid JSON: %s" % (what, exc)) from exc
    if not isinstance(obj, dict):
        raise CheckpointError("%s must be a JSON object" % (what,))
    return obj


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _read_archive(path):
    """Read every array, checking zip integrity, bounds and CRCs.

    The whole file is read into memory first so a truncated or partially
    corrupt archive fails here, before the caller sees any data.
    """
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise CheckpointError("cannot read checkpoint %s: %s" % (path, exc)) from exc
    if size > MAX_CHECKPOINT_BYTES:
        raise CheckpointError(
            "checkpoint %s is %d bytes, above the %d byte budget"
            % (path, size, MAX_CHECKPOINT_BYTES))
    try:
        blob = path.read_bytes()
    except OSError as exc:
        raise CheckpointError("cannot read checkpoint %s: %s" % (path, exc)) from exc
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            infos = archive.infolist()
            if archive.testzip() is not None:
                raise CheckpointError("checkpoint %s fails its CRC check" % (path,))
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise CheckpointError(
                    "checkpoint archive contains duplicate arrays: %r" % (names,))
            arrays = {}
            for info in infos:
                if info.file_size > MAX_CHECKPOINT_BYTES:
                    raise CheckpointError(
                        "checkpoint array %r is above the checkpoint size budget"
                        % (info.filename,))
                with archive.open(info) as fh:
                    payload = fh.read()
                loaded = np.load(io.BytesIO(payload), allow_pickle=False)
                if isinstance(loaded, np.lib.npyio.NpzFile):
                    raise CheckpointError(
                        "checkpoint member %r is a nested archive" % (info.filename,))
                arrays[Path(info.filename).stem] = np.array(loaded, copy=True)
    except CheckpointError:
        raise
    except (zipfile.BadZipFile, EOFError, OSError, ValueError, KeyError) as exc:
        raise CheckpointError("unreadable or truncated checkpoint %s: %s" % (path, exc)) from exc
    if not arrays:
        raise CheckpointError("checkpoint %s is empty" % (path,))
    return arrays


def _atomic_write_npz(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".dptrain-", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        writer(tmp_name)
        size = os.path.getsize(tmp_name)
        if size > MAX_CHECKPOINT_BYTES:
            raise CheckpointError(
                "checkpoint would be %d bytes, above the %d byte budget"
                % (size, MAX_CHECKPOINT_BYTES))
        # mkstemp creates 0600; give the checkpoint the usual umask-derived
        # permissions so audits and fixtures can be shared like the legacy ones.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp_name, 0o666 & ~umask)
        os.replace(tmp_name, str(path))
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


# ----------------------------------------------------------------------
# legacy (v1) reader
# ----------------------------------------------------------------------
def _legacy_scalar(arrays, name):
    arr = np.asarray(arrays[name])
    if arr.size != 1:
        raise CheckpointError("legacy field %r must be a scalar" % (name,))
    return arr.reshape(-1)[0]


def _parse_legacy(arrays, path):
    """Parse the v1 layout, accepting the shapes older builds used.

    The canonical layout is ``params`` plus a JSON ``meta`` array.  Older builds
    also wrote ``step``/``epsilon`` as scalar arrays; both are accepted, but if
    both spellings are present they must agree.
    """
    names = set(arrays)
    unexpected = names - _LEGACY_ARRAYS - {"step", "epsilon", "version"}
    if "params" not in names:
        raise CheckpointError(
            "legacy checkpoint %s has no parameter vector (found %r)"
            % (path, sorted(names))
        )
    if unexpected:
        raise CheckpointError(
            "legacy checkpoint %s has an unexpected layout (unexpected=%r)"
            % (path, sorted(unexpected))
        )
    if "meta" in names:
        meta = _json_object(_meta_string(arrays["meta"]))
    else:
        meta = {}
    version = meta.get("version")
    if version is None and "version" in names:
        version = _legacy_scalar(arrays, "version")
    if version is None:
        version = LEGACY_VERSION
    if not _is_int(version) or int(version) != LEGACY_VERSION:
        raise CheckpointError("unsupported checkpoint version: %r" % (version,))

    if "step" in meta:
        step = _int_field(meta, "step", minimum=0)
        if "step" in names and int(_legacy_scalar(arrays, "step")) != step:
            raise CheckpointError("legacy checkpoint records conflicting step values")
    elif "step" in names:
        step = _int_field({"step": _legacy_scalar(arrays, "step")}, "step", minimum=0)
    else:
        raise CheckpointError("legacy checkpoint has no optimizer step")

    spent = None
    for key in ("spent_epsilon", "epsilon"):
        if key in meta:
            value = _float_field(meta, key, minimum=0.0)
            if spent is not None and not math.isclose(spent, value, rel_tol=0.0, abs_tol=1e-12):
                raise CheckpointError(
                    "legacy checkpoint records conflicting epsilon values: %r vs %r"
                    % (spent, value)
                )
            spent = value
    if "epsilon" in names:
        value = _float_field({"epsilon": _legacy_scalar(arrays, "epsilon")},
                             "epsilon", minimum=0.0)
        if spent is not None and not math.isclose(spent, value, rel_tol=0.0, abs_tol=1e-12):
            raise CheckpointError(
                "legacy checkpoint records conflicting epsilon values: %r vs %r"
                % (spent, value)
            )
        spent = value
    if spent is None:
        spent = 0.0

    extra = meta.get("extra", {})
    if not isinstance(extra, dict):
        raise CheckpointError("legacy checkpoint 'extra' must be an object")
    # Older files may keep the run record at the top level of meta.
    for key in ("q", "sigma", "delta", "batch", "seed", "steps"):
        if key in meta and key not in extra:
            extra = dict(extra)
            extra[key] = meta[key]

    params = _as_float_array("params", arrays["params"])
    return {
        "version": LEGACY_VERSION,
        "params": params,
        "step": step,
        "spent_epsilon": float(spent),
        "extra": extra,
        "meta": meta,
    }


def _read_companion(path):
    path = Path(path)
    companion = path.with_suffix(".json")
    if not companion.exists():
        return None, companion
    try:
        text = companion.read_text(encoding="utf-8")
    except OSError as exc:
        raise CheckpointError("cannot read legacy companion %s: %s" % (companion, exc)) from exc
    record = _json_object(text, "legacy companion %s" % companion)
    return record, companion


def _legacy_config(record, companion, dataset_n=None, fallback=None, label="legacy record"):
    """Validate the legacy run record and derive (q, sigma, delta, batch, seed, n)."""
    if record is not None and fallback:
        for key, expected in fallback.items():
            if key in record and record[key] is not None:
                try:
                    same = math.isclose(float(record[key]), float(expected),
                                        rel_tol=1e-12, abs_tol=1e-12)
                except (TypeError, ValueError):
                    same = record[key] == expected
                if not same:
                    raise CheckpointError(
                        "legacy %s: %s=%r conflicts with the explicit %r"
                        % (label, key, record[key], expected)
                    )
    if record is None:
        if fallback is None:
            raise CheckpointError(
                "no companion JSON found for legacy checkpoint; pass the recorded "
                "q/sigma/delta/batch/seed explicitly"
            )
        record = dict(fallback)

    q = _float_field(record, "q", minimum=0.0)
    if not (0.0 < q <= 1.0):
        raise CheckpointError("legacy q must be in (0, 1], got %r" % (q,))
    sigma = _float_field(record, "sigma", minimum=0.0, strict_minimum=True)
    delta = _float_field(record, "delta", minimum=0.0, strict_minimum=True)
    if not (0.0 < delta < 1.0):
        raise CheckpointError("legacy delta must be in (0, 1), got %r" % (delta,))
    batch = _int_field(record, "batch", minimum=1)
    seed = _int_field(record, "seed", minimum=0)
    planned = _int_field(record, "steps", default=None, minimum=0)

    if dataset_n is not None and int(dataset_n) > 0:
        n = int(dataset_n)
        implied_q = float(batch) / float(n)
        if abs(implied_q - q) > 1e-9 + 1e-9 * abs(q):
            raise CheckpointError(
                "legacy q=%r conflicts with batch/n=%r (n=%d)" % (q, implied_q, n)
            )
    else:
        n = int(round(float(batch) / q))
        if n < batch or n <= 0:
            raise CheckpointError(
                "legacy q=%r and batch=%r do not describe a valid sampling plan" % (q, batch)
            )
        implied_q = float(batch) / float(n)
        if not math.isclose(implied_q, q, rel_tol=1e-9, abs_tol=1e-12):
            raise CheckpointError(
                "legacy q=%r conflicts with batch/n=%r (n=%d)" % (q, implied_q, n)
            )
    checkpoint_name = record.get("checkpoint")
    if checkpoint_name is not None:
        if not isinstance(checkpoint_name, str):
            raise CheckpointError("legacy companion 'checkpoint' must be a string")
        referenced = Path(checkpoint_name)
        if companion is not None and referenced.exists():
            # A relative name like "run-a-v1.npz" is resolved next to the
            # companion file, which is how the legacy tooling wrote it.
            target = referenced if referenced.is_absolute() else companion.parent / referenced.name
            if target.resolve() != companion.with_suffix(".npz").resolve():
                raise CheckpointError(
                    "legacy companion points at %r, not this checkpoint" % (checkpoint_name,)
                )
    return {
        "q": float(q),
        "sigma": float(sigma),
        "delta": float(delta),
        "batch": int(batch),
        "seed": int(seed),
        "n": n,
        "planned_steps": planned,
    }


def _check_legacy_extra(extra, cfg, step):
    """Reject a legacy archive whose embedded fields contradict its companion."""
    aliases = {
        "q": cfg["q"], "sigma": cfg["sigma"], "delta": cfg["delta"],
        "batch": cfg["batch"], "seed": cfg["seed"],
    }
    for key, expected in aliases.items():
        if key in extra:
            actual = extra[key]
            if _is_int(expected) and not _is_int(actual):
                raise CheckpointError("legacy extra %r is not an integer: %r" % (key, actual))
            try:
                actual_f = float(actual)
            except (TypeError, ValueError) as exc:
                raise CheckpointError("legacy extra %r is not numeric: %r" % (key, actual)) from exc
            if not math.isclose(actual_f, float(expected), rel_tol=1e-12, abs_tol=1e-12):
                raise CheckpointError(
                    "legacy field conflict: %s.%s=%r but companion says %r"
                    % ("extra", key, actual, expected)
                )
    if "steps" in extra:
        planned = _int_field(extra, "steps", default=None, minimum=0)
        if planned is not None and step > planned:
            raise CheckpointError(
                "legacy field conflict: checkpoint step %d exceeds recorded steps %d"
                % (step, planned)
            )
        if cfg.get("planned_steps") is not None and planned != cfg["planned_steps"]:
            raise CheckpointError(
                "legacy field conflict: extra.steps=%r but companion steps=%r"
                % (planned, cfg["planned_steps"])
            )


# ----------------------------------------------------------------------
# public v1 writer / reader
# ----------------------------------------------------------------------
def save(path, params, step, spent_epsilon, extra=None) -> None:
    """Write a legacy (v1) checkpoint.  New code should use :func:`save_state`."""
    params = _as_float_array("params", params)
    step = _int_field({"step": step}, "step", minimum=0)
    spent = _float_field({"spent_epsilon": spent_epsilon}, "spent_epsilon", minimum=0.0)
    meta = {
        "version": LEGACY_VERSION,
        "step": step,
        "spent_epsilon": spent,
        "extra": _jsonable(extra or {}),
    }

    def write(tmp_name):
        np.savez(tmp_name, params=params, meta=np.asarray(json.dumps(meta, sort_keys=True)))

    _atomic_write_npz(path, write)


def load(path) -> dict:
    """Read a checkpoint without migrating it.

    v2 archives are returned in full.  v1 archives are returned exactly as the
    legacy engine wrote them (``version == 1``); use :func:`migrate_legacy` (or
    :func:`load_executable`) to obtain a resumable state.
    """
    arrays = _read_archive(path)
    version = _peek_version(arrays, path)
    if version == LEGACY_VERSION:
        return _parse_legacy(arrays, path)
    return _parse_state(arrays, path)


def _peek_version(arrays, path):
    if "meta" not in arrays:
        raise CheckpointError("checkpoint %s has no meta array" % (path,))
    meta = _json_object(_meta_string(arrays["meta"]))
    version = meta.get("version")
    if not _is_int(version):
        raise CheckpointError("checkpoint %s has no integer version" % (path,))
    return int(version)


# ----------------------------------------------------------------------
# v1 -> v2 migration
# ----------------------------------------------------------------------
def _replay_sampler(n, batch, seed, step):
    sampler = FixedBatchSampler(n, batch, seed)
    qs = []
    for i in range(step):
        qs.append(float(sampler.plan(i).q))
    return sampler, qs


def _epsilon_for_qs(qs, sigma, delta, orders):
    """Exact RDP composition for the replayed per-step inclusion rates."""
    if not qs:
        return 0.0
    distinct = {}
    for q in qs:
        distinct[q] = distinct.get(q, 0) + 1
    if len(distinct) > 8:
        # Bound the work for pathological short-batch histories: using the
        # largest q for every step is a conservative (never lower) upper bound.
        distinct = {max(distinct): len(qs)}
    total = np.zeros(len(orders), dtype=np.float64)
    for q, count in sorted(distinct.items()):
        total += rdp_vector(q, sigma, orders) * float(count)
    return epsilon_from_rdp(total, delta, orders)


def migrate_legacy(path, config=None, dataset_n=None, model=None,
                   orders=DEFAULT_ORDERS, fallback_config=None):
    """Build a full v2 state from a legacy v1 checkpoint.

    ``path`` is the legacy ``.npz``; its companion JSON is read automatically.
    ``config`` may supply the recorded fields and must agree with the companion
    when both exist (a disagreement is a field conflict).  ``fallback_config``
    is used only when there is no companion at all, e.g. the engine's own
    configuration when resuming a standalone archive.
    Nothing is written and no live engine state is touched; the returned dict
    can be inspected or passed to :func:`save_state`.
    """
    path = Path(path)
    started = _now()
    arrays = _read_archive(path)
    legacy = _parse_legacy(arrays, path)
    record, companion = _read_companion(path)
    if record is None and config is None:
        config = fallback_config
    cfg = _legacy_config(record, companion, dataset_n=dataset_n, fallback=config)
    step = int(legacy["step"])
    if cfg["planned_steps"] is not None and step > cfg["planned_steps"]:
        raise CheckpointError(
            "legacy checkpoint step %d exceeds the recorded run length %d"
            % (step, cfg["planned_steps"])
        )
    _check_legacy_extra(legacy["extra"], cfg, step)

    if model is not None:
        expected = int(model["classes"]) * int(model["dim"]) + int(model["classes"])
        if legacy["params"].size != expected:
            raise CheckpointError(
                "legacy parameter vector has size %d, model expects %d"
                % (legacy["params"].size, expected)
            )

    sampler, qs = _replay_sampler(cfg["n"], cfg["batch"], cfg["seed"], step)
    eps_nominal = epsilon_fixed(cfg["q"], cfg["sigma"], step, cfg["delta"], orders)
    eps_exact = _epsilon_for_qs(qs, cfg["sigma"], cfg["delta"], orders)
    floor = float(legacy["spent_epsilon"])
    eps = max(floor, eps_nominal, eps_exact)
    counts = {}
    for q in qs:
        counts[q] = counts.get(q, 0) + 1

    ledger = {
        "steps": step,
        "q": cfg["q"],
        "sigma": cfg["sigma"],
        "delta": cfg["delta"],
        "epsilon": float(eps),
        "epsilon_floor": floor,
        "epsilon_nominal": float(eps_nominal),
        "epsilon_replayed": float(eps_exact),
        "q_counts": [[float(q), int(c)] for q, c in sorted(counts.items())],
        "spans": ([] if step == 0 else [{
            "start": 0, "stop": step, "q": cfg["q"],
            "sigma": cfg["sigma"], "delta": cfg["delta"],
        }]),
        "source": "legacy-v1",
        "reconstructed": True,
    }
    sampler_state = _jsonable(sampler.state())
    state = {
        "version": STATE_VERSION,
        "params": legacy["params"].copy(),
        "momentum": np.zeros_like(legacy["params"]),
        "step": step,
        "spent_epsilon": float(eps),
        "optimizer": {
            "step": step,
            "version": 0,
            "momentum_available": False,
            "momentum_semantics": "zero-initialized: legacy v1 checkpoints do not store momentum",
            "resume_exact_with_beta_zero": True,
        },
        "sampler": sampler_state,
        "accountant": {
            "attempted": step,
            "q_default": cfg["q"],
            "sigma": cfg["sigma"],
            "delta": cfg["delta"],
            "orders": [int(a) for a in orders],
            "replay_counts": True,
            "floor": float(eps),
            "spent_epsilon": float(eps),
            "q_counts": ledger["q_counts"],
        },
        "ledger": ledger,
        "config": {
            "seed": cfg["seed"],
            "batch": cfg["batch"],
            "sigma": cfg["sigma"],
            "delta": cfg["delta"],
            "steps": cfg["planned_steps"],
        },
        "model": (None if model is None else {
            "classes": int(model["classes"]),
            "dim": int(model["dim"]),
            "n": int(model["n"]) if "n" in model else int(dataset_n or cfg["n"]),
        }),
        "extra": {"seed": cfg["seed"], "batch": cfg["batch"]},
        "migration": {
            "from_version": LEGACY_VERSION,
            "source": str(path),
            "sha256": _sha256(path),
            "companion": None if companion is None else str(companion),
            "momentum": "missing in v1; defined as zeros",
            "epsilon_floor": floor,
            "epsilon_nominal": float(eps_nominal),
            "epsilon_replayed": float(eps_exact),
            "elapsed_ms": 0.0,
        },
    }
    state["migration"]["elapsed_ms"] = (_now() - started) * 1000.0
    return state


def migrate_file(legacy_path, out_path, config=None, dataset_n=None, model=None,
                 orders=DEFAULT_ORDERS):
    """Migrate ``legacy_path`` and atomically write the full v2 checkpoint."""
    state = migrate_legacy(legacy_path, config=config, dataset_n=dataset_n,
                           model=model, orders=orders)
    save_state(out_path, state)
    return state


# ----------------------------------------------------------------------
# v2 full-state writer / reader
# ----------------------------------------------------------------------
def save_state(path, state) -> None:
    """Write a full v2 checkpoint atomically."""
    prepared = _prepare_state(state)
    meta = {
        "version": STATE_VERSION,
        "step": prepared["step"],
        "spent_epsilon": prepared["spent_epsilon"],
        "optimizer": prepared["optimizer"],
        "sampler": prepared["sampler"],
        "accountant": prepared["accountant"],
        "ledger": prepared["ledger"],
        "config": prepared["config"],
        "model": prepared["model"],
        "extra": prepared["extra"],
        "migration": prepared.get("migration"),
    }

    def write(tmp_name):
        np.savez_compressed(
            tmp_name,
            params=prepared["params"],
            momentum=prepared["momentum"],
            meta=np.asarray(json.dumps(_jsonable(meta), sort_keys=True)),
        )

    _atomic_write_npz(path, write)


def _prepare_state(state):
    if not isinstance(state, dict):
        raise CheckpointError("checkpoint state must be a dict")
    params = _as_float_array("params", state.get("params"))
    momentum = _as_float_array("momentum", state.get("momentum"), size=params.size)
    step = _int_field(state, "step", minimum=0)
    optimizer = dict(state.get("optimizer") or {})
    if "step" in optimizer and int(optimizer["step"]) != step:
        raise CheckpointError("optimizer.step conflicts with checkpoint step")
    optimizer["step"] = step
    optimizer.setdefault("version", 0)
    optimizer.setdefault("momentum_available", True)
    optimizer.setdefault("momentum_semantics", "restored")
    optimizer.setdefault("resume_exact_with_beta_zero", True)
    sampler = _validate_sampler(state.get("sampler"))
    accountant = dict(state.get("accountant") or {})
    attempted = _int_field(accountant, "attempted", default=step, minimum=0)
    _sigma = accountant.get("sigma", state.get("config", {}).get("sigma", 0.0))
    try:
        _sigma_value = float(_sigma)
    except (TypeError, ValueError) as exc:
        raise CheckpointError("checkpoint sigma must be numeric") from exc
    if attempted > 0 and (not math.isfinite(_sigma_value) or _sigma_value <= 0.0):
        raise CheckpointError(
            "cannot checkpoint %d charged steps with sigma=%r: the ledger would be infinite"
            % (attempted, _sigma))
    if attempted < step:
        raise CheckpointError(
            "accountant.attempted %d is below checkpoint step %d" % (attempted, step)
        )
    accountant["attempted"] = attempted
    q_default = _float_field(accountant, "q_default", default=0.0, minimum=0.0)
    sigma = _float_field(accountant, "sigma", default=0.0, minimum=0.0)
    delta = _float_field(accountant, "delta", default=1e-5, minimum=0.0, strict_minimum=True)
    orders = accountant.get("orders", list(DEFAULT_ORDERS))
    orders = [int(a) for a in orders]
    accountant.update({
        "q_default": q_default, "sigma": sigma, "delta": delta,
        "orders": orders,
        "floor": _float_field(accountant, "floor", default=0.0, minimum=0.0),
        "q_counts": _jsonable(accountant.get("q_counts", [])),
    })
    ledger = dict(state.get("ledger") or {})
    recomputed = epsilon_fixed(q_default, sigma, attempted, delta, orders)
    q_counts = accountant["q_counts"]
    replay_counts = bool(accountant.get("replay_counts", False))
    if q_counts and replay_counts:
        counted = sum(int(count) for _, count in q_counts)
        if counted != attempted:
            raise CheckpointError(
                "accountant q_counts sum %d conflicts with attempted %d"
                % (counted, attempted)
            )
        total = np.zeros(len(orders), dtype=np.float64)
        for q_value, count in q_counts:
            total += rdp_vector(float(q_value), sigma, orders) * float(count)
        replayed = epsilon_from_rdp(total, delta, orders)
    else:
        replayed = 0.0
    effective = max(recomputed, replayed, accountant["floor"])
    recorded = ledger.get("epsilon", state.get("spent_epsilon", effective))
    recorded = _float_field({"epsilon": recorded}, "epsilon", minimum=0.0)
    reported = state.get("spent_epsilon", recorded)
    reported = _float_field({"spent_epsilon": reported}, "spent_epsilon", minimum=0.0)
    if recorded + 1e-12 < max(recomputed, replayed):
        raise CheckpointError(
            "ledger under-reports epsilon: recorded %r < recomputed %r / replayed %r"
            % (recorded, recomputed, replayed)
        )
    if reported + 1e-12 < max(recomputed, replayed):
        raise CheckpointError(
            "spent_epsilon %r is below the recomputed composition %r"
            % (reported, max(recomputed, replayed))
        )
    effective = max(effective, recorded, reported)
    ledger.update({
        "steps": attempted,
        "q": q_default,
        "sigma": sigma,
        "delta": delta,
        "epsilon": float(effective),
        "epsilon_recomputed": float(recomputed),
        "epsilon_replayed": float(replayed),
        "epsilon_floor": float(accountant["floor"]),
        "orders": orders,
    })
    ledger.setdefault("spans", [] if attempted == 0 else [{
        "start": 0, "stop": attempted, "q": q_default,
        "sigma": sigma, "delta": delta,
    }])
    accountant["spent_epsilon"] = float(effective)
    config = state.get("config", {})
    if not isinstance(config, dict):
        raise CheckpointError("checkpoint config must be an object")
    model = state.get("model")
    if model is not None and not isinstance(model, dict):
        raise CheckpointError("checkpoint model must be an object or null")
    extra = state.get("extra", {})
    if not isinstance(extra, dict):
        raise CheckpointError("checkpoint extra must be an object")
    return {
        "version": STATE_VERSION,
        "params": params,
        "momentum": momentum,
        "step": step,
        "spent_epsilon": float(effective),
        "optimizer": _jsonable(optimizer),
        "sampler": _jsonable(sampler),
        "accountant": _jsonable(accountant),
        "ledger": _jsonable(ledger),
        "config": _jsonable(config),
        "model": _jsonable(model),
        "extra": _jsonable(extra),
        "migration": _jsonable(state.get("migration")),
    }


def _parse_state(arrays, path):
    names = set(arrays)
    if names != set(_STATE_ARRAYS):
        raise CheckpointError(
            "v2 checkpoint %s has a conflicting layout (missing=%r, unexpected=%r)"
            % (path, sorted(set(_STATE_ARRAYS) - names), sorted(names - set(_STATE_ARRAYS)))
        )
    meta = _json_object(_meta_string(arrays["meta"]))
    version = meta.get("version")
    if not _is_int(version) or int(version) != STATE_VERSION:
        raise CheckpointError("unsupported checkpoint version: %r" % (version,))
    params = _as_float_array("params", arrays["params"])
    momentum = _as_float_array("momentum", arrays["momentum"], size=params.size)
    state = {
        "version": STATE_VERSION,
        "params": params,
        "momentum": momentum,
        "step": meta.get("step"),
        "spent_epsilon": meta.get("spent_epsilon", 0.0),
        "optimizer": meta.get("optimizer", {}),
        "sampler": meta.get("sampler", {}),
        "accountant": meta.get("accountant", {}),
        "ledger": meta.get("ledger", {}),
        "config": meta.get("config", {}),
        "model": meta.get("model"),
        "extra": meta.get("extra", {}),
        "migration": meta.get("migration"),
    }
    prepared = _prepare_state(state)
    prepared["version"] = STATE_VERSION
    return prepared


def load_executable(path, config=None, dataset_n=None, model=None,
                    orders=DEFAULT_ORDERS, fallback_config=None):
    """Read any supported checkpoint into a full, validated v2 state.

    A v1 archive is migrated (see :func:`migrate_legacy`).  This function never
    mutates live training state; callers apply the result themselves.
    """
    arrays = _read_archive(path)
    version = _peek_version(arrays, path)
    if version == STATE_VERSION:
        state = _parse_state(arrays, path)
        if dataset_n is not None and int(dataset_n) > 0:
            recorded = (state.get("model") or {}).get("n")
            if recorded is not None and int(recorded) != int(dataset_n):
                raise CheckpointError(
                    "checkpoint model n=%r conflicts with dataset n=%d"
                    % (recorded, int(dataset_n))
                )
            if int(state["sampler"]["n"]) != int(dataset_n):
                raise CheckpointError(
                    "checkpoint sampler n=%r conflicts with dataset n=%d"
                    % (state["sampler"]["n"], int(dataset_n))
                )
        return state
    if version == LEGACY_VERSION:
        return migrate_legacy(path, config=config, dataset_n=dataset_n,
                              model=model, orders=orders,
                              fallback_config=fallback_config)
    raise CheckpointError("unsupported checkpoint version: %r" % (version,))


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _sha256(path):
    digest = hashlib.sha256()
    try:
        with open(str(path), "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _now():
    import time
    return time.perf_counter()
