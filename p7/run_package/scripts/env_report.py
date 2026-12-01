"""P7 environment report (no model is loaded): package data hashes, pre-registration commit, GPU and library versions,
whether the models are in the cache and the three P4 fine-tuned adapters where the run script looks for them, and the
plan of run_all_windows.ps1 with the expected time of every stage (speeds measured in P4-P6, see EST in common.py).
Usage: python scripts/env_report.py [--adapter_root C:\\p4\\adapters] [--seeds 1,2,3] [--p4 yes|no] [--backend hf|mock|tiny]
Exits 0 unless the data hashes do not match the manifest. A missing GPU or library is only reported here: it makes the
smoke test fail, and a failed smoke test stops the run."""
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # works also under PYTHONSAFEPATH

import argparse, json, math, os, shutil
from pathlib import Path
from common import (EST, data_dir, env_info, load_config, out_root, prereg_commit, read_jsonl, results_dir, run_main,
                    verify_manifest, write_json)


def model_cache(cfg):
    """Is the pinned snapshot of every model already in the Hugging Face cache? (Nothing is downloaded then.)"""
    home = os.environ.get("HF_HOME", "")
    hub = Path(os.environ.get("HF_HUB_CACHE") or (Path(home) / "hub" if home else Path.home() / ".cache" / "huggingface" / "hub"))
    out = {}
    for m in cfg["models"]:
        snap = hub / ("models--" + m["repo"].replace("/", "--")) / "snapshots" / m["revision"]
        out[m["tag"]] = {"snapshot": str(snap), "present": snap.is_dir() and any(snap.glob("*.safetensors"))}
    return out


def plan(cfg, seeds, p4_seeds):
    """Expected minutes of every stage of run_all_windows.ps1, from the row counts of the data files (rough)."""
    d = data_dir()
    count = lambda name, v: sum(1 for r in read_jsonl(d / name) if r.get("variant") == v)  # noqa: E731
    main_v1c, main_v1 = count("items_p7_main.jsonl", "V1C"), count("items_p7_main.jsonl", "V1")
    main_v2c, sub_v2c = count("items_p7_main.jsonl", "V2C"), count("items_p7_sub.jsonl", "V2C")
    S = cfg["sft"]
    n_seq = len(read_jsonl(d / Path(S["train_file"]).name)) * S["epochs"]
    L, inf, ad = EST["load_s"], EST["infer_s_per_item"], EST["adapter_infer_factor"]
    rows = [("s0_env + s1 smoke test (fine-tuning 2 steps on the 8 longest training rows; Qwen3-8B on the longest V1C prompt)", 4 * 60, False),
            (f"b1 Qwen3-8B V1C, main test ({main_v1c} prompts)", L + inf * main_v1c, False),
            (f"b2 Qwen3-8B V1, main test ({main_v1} prompts)", L + inf * main_v1, False),
            (f"b3 Qwen3-4B V2C, main and secondary test ({main_v2c + sub_v2c} prompts)", L + inf * (main_v2c + sub_v2c), False)]
    for s in seeds:
        rows.append((f"t{s} fine-tuning seed {s} ({math.ceil(n_seq / S['grad_accum'])} steps, {n_seq} sequences)",
                     L + EST["sft_s_per_sequence"] * n_seq, False))
        rows.append((f"e{s} seed {s} adapter, V2C, main and secondary test ({main_v2c + sub_v2c} prompts)",
                     L + ad * inf * (main_v2c + sub_v2c), False))
    for s in p4_seeds:
        rows.append((f"p{s} P4 adapter sft_s{s}, V2C, main test ({main_v2c} prompts) - optional, last", L + ad * inf * main_v2c, True))
    return [{"stage": name, "expected_minutes": round(sec / 60), "optional": opt} for name, sec, opt in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_root", default=r"C:\p4\adapters", help="folder of the P4 adapters sft_s1..s3 (optional last stage)")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--p4", default="yes", choices=["yes", "no"], help="no = the optional last stage is not run (-NoP4)")
    ap.add_argument("--backend", default="hf", choices=["hf", "mock", "tiny"])
    a = ap.parse_args()
    cfg = load_config()
    man = verify_manifest()
    info = env_info()
    info["backend"] = a.backend
    info["manifest_sha256"] = man["sha256"]
    info["prereg_commit"] = prereg_commit()
    marker = "MOCK_ADAPTER.txt" if a.backend == "mock" else "adapter_model.safetensors"
    info["p4_adapters_found"] = {f"sft_s{s}": (Path(a.adapter_root) / f"sft_s{s}" / marker).is_file() for s in (1, 2, 3)}
    info["model_cache"] = model_cache(cfg)
    info["disk_free_gb"] = round(shutil.disk_usage(out_root()).free / 2**30, 1)
    seeds = [s.strip() for s in a.seeds.split(",") if s.strip()]
    p4_seeds = [s for s in seeds if a.p4 == "yes" and info["p4_adapters_found"].get(f"sft_s{s}")]
    info["plan"] = plan(cfg, seeds, p4_seeds)
    d = out_root() / "results"
    if a.backend != "hf":
        d = results_dir(a.backend, False)
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "env.json", info)
    keys = ("cuda_available", "gpu", "torch", "transformers", "peft", "bitsandbytes", "prereg_commit", "p4_adapters_found", "disk_free_gb")
    print(json.dumps({k: info.get(k) for k in keys}, ensure_ascii=False, default=str))
    if a.backend == "hf":
        for tag, c in info["model_cache"].items():
            print(f"model {tag}: " + ("in the cache" if c["present"] else f"NOT in the cache ({c['snapshot']} missing) - the stages with it will try to download it"))
    if info["prereg_commit"] is None:
        print("WARNING: P7_COMMIT.txt missing or invalid - the full runs will refuse to start (smoke tests still run)")
    if info["disk_free_gb"] < 2:
        print(f"WARNING: only {info['disk_free_gb']} GB free on this drive; adapters and checkpoints need about 1 GB")
    for s in seeds:
        if a.p4 == "yes" and not info["p4_adapters_found"].get(f"sft_s{s}"):
            print(f"NOTE: P4 adapter sft_s{s} not found under {a.adapter_root}; its optional last stage p{s} will be skipped")
    core = sum(r["expected_minutes"] for r in info["plan"] if not r["optional"])
    opt = sum(r["expected_minutes"] for r in info["plan"] if r["optional"])
    print("PLAN (expected times from the speeds measured in P4-P6: about 7 s per answer, about 40 min per fine-tuning seed;")
    print("      every stage prints a measured ETA while it runs):")
    for r in info["plan"]:
        print(f"  {r['expected_minutes']:>4} min  {r['stage']}")
    print(f"  {core:>4} min  TOTAL without the optional last stage (about {core / 60:.1f} hours)")
    if opt:
        print(f"  {core + opt:>4} min  TOTAL with the optional last stage (about {(core + opt) / 60:.1f} hours)")


if __name__ == "__main__":
    run_main(main, "env_report")
