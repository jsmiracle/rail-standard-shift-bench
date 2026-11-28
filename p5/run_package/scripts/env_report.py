"""P5 environment report (no model is loaded): package data hashes, pre-registration commit, GPU and library versions,
and whether the three P4 fine-tuned adapters are where the run script looks for them."""
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # works also under PYTHONSAFEPATH

import argparse, json
from pathlib import Path
from common import env_info, out_root, prereg_commit, verify_manifest, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_root", default=r"C:\p4\adapters")
    a = ap.parse_args()
    man = verify_manifest()
    info = env_info()
    info["manifest_sha256"] = man["sha256"]
    info["prereg_commit"] = prereg_commit()
    info["p4_adapters_found"] = {f"sft_s{s}": (Path(a.adapter_root) / f"sft_s{s}" / "adapter_model.safetensors").is_file()
                                 for s in (1, 2, 3)}
    d = out_root() / "results"
    d.mkdir(parents=True, exist_ok=True)
    write_json(d / "env.json", info)
    keys = ("cuda_available", "gpu", "torch", "transformers", "peft", "bitsandbytes", "prereg_commit", "p4_adapters_found")
    print(json.dumps({k: info.get(k) for k in keys}, ensure_ascii=False, default=str))
    if info["prereg_commit"] is None:
        print("WARNING: P5_COMMIT.txt missing or invalid - the full runs will refuse to start (smoke tests still run)")


if __name__ == "__main__":
    main()
