import argparse
import importlib
import os
import sys
import traceback

import numpy as np
import torch
import xarray as xr

REPO = None


def frame_kind(frame):
    path = os.path.abspath(frame.filename)
    if "site-packages" in path:
        return "third-party library"
    if path.startswith(os.path.join(REPO, "S2D4P") + os.sep):
        return "S2D4P library"
    return "validation script"


def report_error(exc, indent="    "):
    frames = traceback.extract_tb(exc.__traceback__)
    print(
        f"{indent}error: {type(exc).__name__}: {str(exc).strip()[:300] or '(no message)'}"
    )
    if not frames:
        print(f"{indent}raised at: unknown")
        return
    inner = frames[-1]
    rel = os.path.relpath(os.path.abspath(inner.filename), REPO)
    print(
        f"{indent}raised at: {rel}:{inner.lineno} in {inner.name}()  [{frame_kind(inner)}]"
    )
    if frame_kind(inner) != "S2D4P library":
        s2d4p = [f for f in frames if frame_kind(f) == "S2D4P library"]
        if s2d4p:
            caller = s2d4p[-1]
            crel = os.path.relpath(os.path.abspath(caller.filename), REPO)
            print(
                f"{indent}called from: {crel}:{caller.lineno} in {caller.name}()  [S2D4P library]"
            )


def attempt(fn):
    try:
        return fn(), None
    except Exception as err:
        return None, err


def fmt(x):
    return f"{float(x):.8g}"


def show_tensor(t):
    if t.numel() <= 12:
        return str(t.flatten().tolist())
    return f"sum {fmt(t.sum())} over {t.numel()} values"


def make_context(core_abc, generator, generative_modeling):
    ctx_cls = core_abc.GenerativeContext
    try:
        return ctx_cls(generator=generator, generative_modeling=generative_modeling)
    except TypeError:
        ctx = ctx_cls()
        ctx.generator = generator
        ctx.generative_modeling = generative_modeling
        return ctx


class CallSpy(torch.nn.Module):
    def __init__(self, inner, name, log):
        super().__init__()
        self.inner = inner
        self.name = name
        self.log = log

    def forward(self, data, target, target_mask=None, print_loss=False):
        rec = {
            "name": self.name,
            "data_obj": data,
            "target_obj": target,
            "data_snap": data.detach().clone(),
            "target_snap": target.detach().clone(),
        }
        self.log.append(rec)
        loss = self.inner(data, target, target_mask, print_loss=print_loss)
        rec["loss"] = loss.detach().clone()
        return loss


def instrument(pipe):
    log = []
    for i, name in enumerate(pipe.steps):
        pipe.pipeline[i] = CallSpy(pipe.pipeline[i], name, log)
    return log


def run_traced(pipe, data, target, label, expected_raw=None):
    print(f"\n  [{label}]")
    print(f"    steps: {pipe.steps}")
    print(f"    weights: {pipe.config.loss_weights}")
    print(
        f"    input data shape: {tuple(data.shape)}   input target shape: {tuple(target.shape)}"
    )
    snap_d, snap_t = data.clone(), target.clone()
    log = instrument(pipe)
    val, err = attempt(lambda: pipe(data, target))
    if err is not None:
        report_error(err)
        return None
    total, parts = val

    print(f"    call order: {[r['name'] for r in log]}")
    running = 0.0
    for idx, (rec, w) in enumerate(zip(log, pipe.config.loss_weights)):
        name = rec["name"]
        raw = float(rec["loss"])
        contrib = w * raw
        running += contrib
        reported = float(parts[name])
        print(f"    term {idx} '{name}'")
        print(
            f"      data object id: original {id(data)}, received {id(rec['data_obj'])}"
        )
        print(
            f"      target object id: original {id(target)}, received {id(rec['target_obj'])}"
        )
        print(
            f"      data values: original {show_tensor(snap_d)}, received {show_tensor(rec['data_snap'])}"
        )
        print(
            f"      target values: original {show_tensor(snap_t)}, received {show_tensor(rec['target_snap'])}"
        )
        print(
            f"      loss: term output {fmt(raw)}, reported by pipeline {fmt(reported)}"
        )
        print(f"      weight: {w}")
        print(f"      weighted contribution: {fmt(raw)} x {w} = {fmt(contrib)}")
        print(f"      running total: {fmt(running)}")
        if expected_raw and name in expected_raw:
            print(
                f"      hand-computed value: {fmt(expected_raw[name])}, term output: {fmt(raw)}"
            )
    print(f"    total from pipeline: {fmt(total)}")
    print(f"    sum of weighted contributions: {fmt(running)}")
    print(
        f"    data before call: {show_tensor(snap_d)}, after call: {show_tensor(data)}"
    )
    print(
        f"    target before call: {show_tensor(snap_t)}, after call: {show_tensor(target)}"
    )
    return total, parts


def req1(mods):
    print("\n" + "=" * 78)
    print(
        "REQUIREMENT 1: Loss terms are called sequentially with the correct inputs and"
    )
    print("targets, and individual contributions are weighted and aggregated correctly")
    print("=" * 78)
    loss = mods["loss"]
    Step = loss.LossStepConfig
    w = xr.DataArray(torch.ones(5).numpy(), dims=("x",))

    cfg = loss.LosspipelineConfig(
        loss_pipeline=[Step(name="mse"), Step(name="frobenius_norm"), Step(name="mse")],
        loss_weights=[0.2, 0.3, 0.5],
    )
    pipe = cfg.build(weights=w, num_output_dimensions=2)
    g = torch.Generator().manual_seed(11)
    data = torch.randn(6, 1, 5, generator=g)
    target = torch.randn(6, 1, 5, generator=g)
    hand_mse = float(((data - target) ** 2).mean())
    run_traced(
        pipe,
        data,
        target,
        "weights 0.2 / 0.3 / 0.5",
        expected_raw={"mse": hand_mse, "mse_2": hand_mse},
    )
    print(f"    hand-computed MSE of this data and target: {fmt(hand_mse)}")

    cfg0 = loss.LosspipelineConfig(
        loss_pipeline=[Step(name="mse"), Step(name="mse")], loss_weights=[1.0, 0.0]
    )
    run_traced(
        cfg0.build(weights=w, num_output_dimensions=2),
        data,
        target,
        "weights 1.0 / 0.0",
    )


def req2(mods):
    print("\n" + "=" * 78)
    print("REQUIREMENT 2: Loss terms act on the original input and target only")
    print("=" * 78)
    loss = mods["loss"]
    Step = loss.LossStepConfig
    w = xr.DataArray(torch.ones(5).numpy(), dims=("x",))
    ctx = make_context(mods["core_abc"], generator=True, generative_modeling=False)
    cfg = loss.LosspipelineConfig(
        loss_pipeline=[
            Step(name="mse"),
            Step(name="crps"),
            Step(name="frobenius_norm"),
        ],
        loss_weights=[0.5, 0.25, 0.25],
    )
    pipe = cfg.build(weights=w, num_output_dimensions=2, generative_context=ctx)
    g = torch.Generator().manual_seed(21)
    ensemble = torch.randn(3, 2, 1, 5, generator=g)
    target = torch.randn(2, 1, 5, generator=g)
    run_traced(pipe, ensemble, target, "generator ensemble, 3 members")


def req3(mods):
    print("\n" + "=" * 78)
    print("REQUIREMENT 3: Each loss accepts expected shapes and raises errors for")
    print("incompatible shapes, across various inputs and targets")
    print("=" * 78)
    uu = mods["utils_loss"]
    loss = mods["loss"]
    ones5 = xr.DataArray(torch.ones(5).numpy(), dims=("x",))
    ones4 = xr.DataArray(torch.ones(4).numpy(), dims=("x",))
    ctx_plain = make_context(
        mods["core_abc"], generator=False, generative_modeling=False
    )
    ctx_gen = make_context(mods["core_abc"], generator=True, generative_modeling=False)

    def build(kind):
        if kind == "mse":
            return uu.WeightedMSE(
                weights=ones5, reduction="mean", num_output_dimensions=2
            )
        if kind == "mse, weights length 4":
            return uu.WeightedMSE(
                weights=ones4, reduction="mean", num_output_dimensions=2
            )
        if kind == "frobenius":
            return uu.Frobenius_norm(
                weights=ones5,
                reduction="sum",
                num_output_dimensions=2,
                generative_context=ctx_plain,
            )
        return uu.WeightedCRPS(
            weights=ones5,
            reduction="mean",
            num_output_dimensions=2,
            generative_context=ctx_gen,
        )

    cases = [
        ("mse", "matched", (2, 1, 5), (2, 1, 5), None),
        ("mse", "batch of one", (1, 1, 5), (1, 1, 5), None),
        ("mse", "three channels", (2, 3, 5), (2, 3, 5), None),
        ("mse", "spatial size mismatch", (2, 1, 5), (2, 1, 4), RuntimeError),
        ("mse", "extra dimension in data", (2, 1, 1, 5), (2, 1, 5), RuntimeError),
        (
            "mse, weights length 4",
            "weights 4 vs data 5",
            (2, 1, 5),
            (2, 1, 5),
            RuntimeError,
        ),
        ("frobenius", "matched", (2, 1, 5), (2, 1, 5), None),
        ("frobenius", "three channels", (2, 3, 5), (2, 3, 5), None),
        ("frobenius", "batch mismatch", (3, 1, 5), (2, 1, 5), AssertionError),
        ("frobenius", "spatial size mismatch", (2, 1, 5), (2, 1, 4), AssertionError),
        ("crps", "3-member ensemble", (3, 2, 1, 5), (2, 1, 5), None),
        ("crps", "1-member ensemble", (1, 2, 1, 5), (2, 1, 5), None),
        ("crps", "missing sample dimension", (2, 1, 5), (2, 1, 5), ValueError),
        ("crps", "batch mismatch", (3, 4, 1, 5), (2, 1, 5), ValueError),
        ("crps", "spatial size mismatch", (3, 2, 1, 4), (2, 1, 5), ValueError),
    ]
    print("\n  Single loss calls")
    for kind, label, ds, ts, expect in cases:
        g = torch.Generator().manual_seed(0)
        data = torch.randn(ds, generator=g)
        target = torch.randn(ts, generator=g)
        exp_txt = "accepted" if expect is None else expect.__name__
        print(f"\n    {kind} | {label}")
        print(f"      data shape: {ds}   target shape: {ts}")
        val, err = attempt(lambda: build(kind)(data, target))
        if err is not None:
            report_error(err)
            actual = type(err).__name__
        else:
            print(f"      loss value: {fmt(val)}")
            actual = "accepted"
        print(f"      outcome: expected {exp_txt}, actual {actual}")

    pipe_cases = [
        ("matched rank 3", (2, 1, 5), (2, 1, 5), None),
        ("target rank 2", (2, 1, 5), (2, 5), AssertionError),
        ("target rank 4", (2, 1, 5), (2, 1, 5, 1), AssertionError),
        ("data extra dimension", (2, 1, 1, 5), (2, 1, 5), RuntimeError),
    ]
    print("\n  Pipeline calls (one mse term)")
    for label, ds, ts, expect in pipe_cases:
        g = torch.Generator().manual_seed(0)
        data = torch.randn(ds, generator=g)
        target = torch.randn(ts, generator=g)
        pipe = loss.LosspipelineConfig(
            loss_pipeline=[loss.LossStepConfig(name="mse")]
        ).build(weights=ones5, num_output_dimensions=2)
        exp_txt = "accepted" if expect is None else expect.__name__
        print(f"\n    {label}")
        print(f"      data shape: {ds}   target shape: {ts}")
        val, err = attempt(lambda: pipe(data, target))
        if err is not None:
            report_error(err)
            actual = type(err).__name__
        else:
            print(f"      total: {fmt(val[0])}")
            actual = "accepted"
        print(f"      outcome: expected {exp_txt}, actual {actual}")


def req4(mods):
    print("\n" + "=" * 78)
    print(
        "REQUIREMENT 4: Zero input and ones target give the expected numerical results"
    )
    print("=" * 78)
    loss = mods["loss"]
    uu = mods["utils_loss"]
    Step = loss.LossStepConfig
    ones5 = xr.DataArray(torch.ones(5).numpy(), dims=("x",))
    ctx_plain = make_context(
        mods["core_abc"], generator=False, generative_modeling=False
    )
    ctx_gen = make_context(mods["core_abc"], generator=True, generative_modeling=False)

    zeros = torch.zeros(2, 1, 5)
    ones = torch.ones(2, 1, 5)
    mse = uu.WeightedMSE(weights=ones5, reduction="mean", num_output_dimensions=2)
    frob = uu.Frobenius_norm(
        weights=ones5,
        reduction="sum",
        num_output_dimensions=2,
        generative_context=ctx_plain,
    )
    crps = uu.WeightedCRPS(
        weights=ones5,
        reduction="mean",
        num_output_dimensions=2,
        generative_context=ctx_gen,
    )

    print("\n  Single losses")
    for label, fn, expected in [
        ("MSE(zeros, ones)", lambda: mse(zeros, ones), 1.0),
        ("Frobenius(zeros, ones)", lambda: frob(zeros, ones), 0.0),
        (
            "CRPS, 1 zero member vs ones",
            lambda: crps(torch.zeros(1, 2, 1, 5), ones),
            1.0,
        ),
        (
            "CRPS, 3 zero members vs ones",
            lambda: crps(torch.zeros(3, 2, 1, 5), ones),
            1.0,
        ),
    ]:
        print(f"\n    {label}")
        val, err = attempt(fn)
        if err is not None:
            report_error(err)
        else:
            print(f"      expected: {fmt(expected)}, computed: {fmt(val)}")

    print("\n  Pipeline: MSE + Frobenius, weights 0.4 / 0.6")
    pipe = loss.LosspipelineConfig(
        loss_pipeline=[Step(name="mse"), Step(name="frobenius_norm")],
        loss_weights=[0.4, 0.6],
    ).build(weights=ones5, num_output_dimensions=2)
    res = run_traced(
        pipe,
        zeros,
        ones,
        "zeros vs ones",
        expected_raw={"mse": 1.0, "frobenius_norm": 0.0},
    )
    if res is not None:
        print(f"    expected total: 0.4*1 + 0.6*0 = 0.4, computed total: {fmt(res[0])}")

    print(
        "\n  Pipeline: MSE + CRPS + Frobenius, weights 0.5 / 0.25 / 0.25, one zero member"
    )
    pipe_g = loss.LosspipelineConfig(
        loss_pipeline=[
            Step(name="mse"),
            Step(name="crps"),
            Step(name="frobenius_norm"),
        ],
        loss_weights=[0.5, 0.25, 0.25],
    ).build(weights=ones5, num_output_dimensions=2, generative_context=ctx_gen)
    res_g = run_traced(
        pipe_g,
        torch.zeros(1, 2, 1, 5),
        ones,
        "one zero member vs ones",
        expected_raw={"mse": 1.0, "crps": 1.0, "frobenius_norm": 0.0},
    )
    if res_g is not None:
        print(
            f"    expected total: 0.5*1 + 0.25*1 + 0.25*0 = 0.75, computed total: {fmt(res_g[0])}"
        )


def main():
    global REPO
    parser = argparse.ArgumentParser(
        description="Requirement-by-requirement S2D4P loss validation."
    )
    parser.add_argument("--repo", default=".", help="Root containing the S2D4P package")
    args = parser.parse_args()
    REPO = os.path.abspath(args.repo)
    sys.path.insert(0, REPO)

    torch.manual_seed(0)
    np.random.seed(0)

    mods = {}
    for key, name in [
        ("core_abc", "S2D4P.core.core_abc"),
        ("loss", "S2D4P.loss.loss"),
        ("utils_loss", "S2D4P.loss.utils_loss"),
    ]:
        val, err = attempt(lambda n=name: importlib.import_module(n))
        if err is not None:
            print(f"Could not import {name}:")
            report_error(err)
            return 1
        mods[key] = val

    for req in [req1, req2, req3, req4]:
        val, err = attempt(lambda r=req: r(mods))
        if err is not None:
            print(f"\nHarness error in {req.__name__} (validation script itself):")
            report_error(err)
    return 0


if __name__ == "__main__":
    sys.exit(main())
