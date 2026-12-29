"""CPU-only bridge from sparse Boost pilot records to the R124 scheduler.

All new 16-GPU video searches use the same two-node model in both GA arms.
Frequency scaling and dense or reserved observations have no input here.
"""

from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path

from unified221 import tcp_topology_model_r124 as tcp

REFERENCE = "cb48b2e9c65da1d6ed0b24440dc4a1bb8ad4459b"
FRAMEWORK = "9be3ea257cf6ed1bf77aec92ca76ea78ec51a035"
MODULE_SHA = "313d9cd5265eb3973ed59c453765a32d776a6f5fed1f00f281da308ad11e71dc"


def require_reference():
    if (
        not __debug__
        or sha256(Path(tcp.__file__).read_bytes()).hexdigest() != MODULE_SHA
    ):
        raise ValueError("unverified TCP topology implementation")


def positive(x):
    if type(x) not in (float, int) or not math.isfinite(x) or x <= 0:
        raise ValueError("non-positive or non-finite timing or throughput")
    return x


def boost_rows(spec, train):
    """Project the preregistered sparse training dictionary onto identity and ms."""
    from register import FRAMES, pure, VIDEO
    from unified221.registry import widths

    if spec["world"] != 16 or spec["model"] not in VIDEO:
        raise ValueError("two-site D46 pilot required")
    legal = list(widths(16, spec["model"]))
    assert spec["menu"] == [[k, 1] for k in legal]
    expected = []
    for row in spec["grid"]:
        if row["split"] != "fit":
            continue
        b, f, h, w = row["shape"]
        assert f not in FRAMES[spec["res"]][1]
        sp = row["sp"]
        assert sp in legal and pure(spec["model"], sp, 16) == (sp, 1)
        k = (spec["model"], spec["res"], h, w, row["op"], b, f, sp, row["target"])
        expected.append(k)
    assert len(set(expected)) == len(expected) and set(expected) == set(train)
    selected = []
    for k in expected:
        if k[-1] != 0:
            continue
        _, _, h, w, op, b, f, sp, _ = k
        if op not in ("DIT", "VAE"):
            raise ValueError("unknown pilot stage")
        selected.append(
            dict(
                op=op, shape=[b, f, h, w], sp=sp, target=0, ms=positive(train[k]["ms"])
            )
        )
    for op in ("DIT", "VAE"):
        selected_sp = [q["sp"] for q in selected if q["op"] == op]
        assert len(selected_sp) == len(legal) + 2 and set(selected_sp) == set(legal)
    return selected


def calibration(spec, train):
    from register import VIDEO
    from unified221.pair_prices import price, binding

    require_reference()
    path = spec["link"]
    assert path["medium"] == "Gloo/TCP" and path["channels"] == 16
    assert spec["pair2"]["operators"] == "op123d"
    prices, seal = price("op123d")
    assert binding(prices, seal) == path["operators"] == spec["pair2"]
    assert prices["wire_manifest"] == path["probe_sha"]
    assert prices["pairs"] == path["layer_pairs"]
    rows = boost_rows(spec, train)
    layers = VIDEO[spec["model"]][0]
    assert layers == spec["geometry"][0]
    by_sp = {p["sp"]: positive(p["measured_delta_ms"]) for p in prices["pairs"]}
    assert len(by_sp) == len(prices["pairs"])
    assert all(q["sp"] in by_sp for q in rows if 1 < q["sp"] <= 8 and q["op"] == "DIT")
    observations = tcp.build_pilot_observations_from_h200_prices(
        rows, prices, num_layers=layers
    )
    # Widths with no possible local gang do not define an intra/cross ratio.
    narrow = [r for r in observations if 1 < r["sp"] <= 8]
    assert all(
        positive(r["cross_aligned_ms"]) >= positive(r["intra_ms"]) for r in narrow
    )
    assert {r["sp"] for r in narrow if r["op"] == "DIT"} == {
        k for k, _ in spec["menu"] if 1 < k <= 8
    }
    speed = positive(path["MiB_s"]) * 2**20 / 1e9
    fit = tcp.fit_arachne_topology_params(narrow, mode="auto", inter_bw_gbps=speed)
    assert speed < 1.0 and fit["resolved_mode"] == "dit_only"
    wide = {}
    for sp, _ in spec["menu"]:
        if sp <= 8:
            continue
        (q,) = [r for r in prices["layers"] if r["sp"] == sp]
        assert q["medium"] == "Gloo/TCP" and q["cross"] and len(set(q["gang"])) == sp
        assert sum(i < 8 for i in q["gang"]) == sp // 2
        wide[str(sp)] = dict(
            sp=sp,
            ms=positive(q["a2a_ms"]),
            directed_bytes=positive(q["directed"]),
            per_byte_ms=positive(q["a2a_ms"]) / q["directed"],
        )
    return dict(
        source=REFERENCE,
        framework=FRAMEWORK,
        sha256=MODULE_SHA,
        operators=seal,
        rows=rows,
        observations=narrow,
        GB_per_s=speed,
        layers=layers,
        fit=fit,
        wide=wide,
    )


def wide_cost(ms, network_ms, params):
    """An inclusive pilot must not pay for the same traffic twice.

    Express a width that is necessarily remote in the upstream local-cost
    units. Its aligned cost is at least the operator communication estimate.
    The scheduler itself then applies its unmodified overlap multiplier.
    """
    measured = positive(ms)
    wire = positive(network_ms)
    aligned = 1 + positive(params["A"]) * math.exp(-positive(params["B"]))
    residual = max(measured - wire, 0.0)
    inclusive = residual + wire
    return dict(
        inclusive_input_ms=measured,
        communication_ms=wire,
        residual_ms=residual,
        aligned_factor=aligned,
        aligned_ms=inclusive,
        job_ms=inclusive / aligned,
    )


def ga_time(spec, task, stage, sp, row, field):
    """Preserve all local-capable predictor outputs exactly, including VAE."""
    assert field in ("native", "boost") and stage in ("DIT", "VAE")
    original = positive(row[field])
    if stage != "DIT" or sp <= 8:
        return original, None
    from link58 import bytes_per_direction

    cfg = spec["tcp124"]
    b, f, h, w = task
    k = (spec["model"], spec["res"], h, w, stage, b, f, sp, 0)
    volume = bytes_per_direction(k, sp // 2)
    rate = positive(cfg["wide"][str(sp)]["per_byte_ms"])
    params = cfg["fit"]["fit_params"]
    coeff = params[sp] if sp in params else params[str(sp)]
    # The physical model already has a separate local+residual price at each split.
    if field == "boost":
        by_site = row["physical"]
        point = by_site[sp // 2] if sp // 2 in by_site else by_site[str(sp // 2)]
        original = positive(point["ms"])
    audit = wide_cost(original, volume * rate, coeff)
    return audit["job_ms"], dict(
        **audit, sp=sp, shape=list(task), bytes_per_direction=volume
    )


def colocate(mapped):
    """Apply the reference relocation to L1 only, preserving all graph edges."""
    require_reference()
    before = deepcopy(mapped)
    result = tcp.colocate_single_node_vae_to_dit(mapped, machine_size=8)
    assert mapped == before
    consumers = {}
    for t in mapped:
        if t["args"]["task_type"] == "DIT":
            for dep in t["dependencies"]:
                consumers.setdefault(dep, []).append(t)
    for a, b in zip(mapped, result, strict=True):
        assert {**a, "gpus": b["gpus"]} == b
        ranks = a["gpus"]
        assert len(ranks) == a["args"]["sp"] == len(set(b["gpus"])) == len(b["gpus"])
        if a["args"]["task_type"] == "VAE" and len(consumers.get(a["name"], ())) == 1:
            dt = consumers[a["name"]][0]
            src, dst = ({g // 8 for g in group} for group in (ranks, dt["gpus"]))
            if (
                len(src) == len(dst) == 1
                and src != dst
                and len(ranks) <= len(dt["gpus"])
            ):
                ranks = sorted(dt["gpus"])[: len(ranks)]
        assert b["gpus"] == ranks
    return result


PROTOCOL = "TCP-124-1.md"
IDENTITY = "GA-physical-with-single-consumer-VAE"
UNIFORM = "independent-equal-layout"


def registration(base, calibrated, uniform):
    """Keep the GA correction separate from the R123 controller and uniform ablation."""
    import json
    from plan58 import committed

    require_reference()
    assert calibrated["sha256"] == MODULE_SHA
    return dict(
        registration=committed(base / PROTOCOL),
        placement=UNIFORM if uniform else IDENTITY,
        calibration=json.loads(json.dumps(calibrated, allow_nan=False)),
    )


def verify_binding(plan):
    """Local check, also run before the first device operation in a sealed job."""
    require_reference()
    record = plan["chronology"]["tcp124"]
    assert plan["kind"] == "video" and plan["world"] == 16
    assert plan["scheme"] in ("five", "megatron")
    assert record["placement"] == (
        UNIFORM if plan["scheme"] == "megatron" else IDENTITY
    )
    assert len(record["registration"]) == 64 and int(record["registration"], 16) > 0
    info = record["calibration"]
    assert (info["sha256"], info["source"], info["framework"]) == (
        MODULE_SHA,
        REFERENCE,
        FRAMEWORK,
    )
    assert (
        info["layers"] == plan["geometry"][0]
        and info["fit"]["resolved_mode"] == "dit_only"
    )
    assert all(row["target"] == 0 for row in info["rows"])
    assert plan["fit"]["native_locks"] == 0 and all(
        k[-1] == 0 for k in plan["fit"]["native"]
    )
    assert plan["chronology"]["video_link"] == plan["provenance"]["link"]


def verify_training(base, plan):
    """CPU preflight reconstructs all inputs before packaging. Never read the oracle."""
    from unified221 import video_fit, network
    from unified221.byte_edge import verify

    verify_binding(plan)
    folder = base / "raw" / plan["provenance"]["pilot"]
    spec, raw, _ = video_fit.validated(folder)
    spec["link"] = network.link_receipt(folder)
    assert spec["link"] == plan["provenance"]["link"]
    assert (spec["model"], spec["res"], spec["menu"]) == (
        plan["model"],
        plan["domain"],
        plan["menu"],
    )
    fit = calibration(spec, video_fit.training(spec, raw))
    expected = registration(base, fit, plan["scheme"] == "megatron")
    verify(plan["chronology"]["tcp124"], expected)
