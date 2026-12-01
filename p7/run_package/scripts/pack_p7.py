"""Last step: zips results/ (logs, raw outputs, training logs, run manifests, env.json; no adapter weights, no checkpoints,
no model cache) with the package's P7_COMMIT.txt, PACKAGE_INFO.txt, config and data manifest into
p7_results_<time>.zip in the package folder, and prints in Russian how many answers every run saved."""
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # works also under PYTHONSAFEPATH

import json, time, zipfile
from common import ROOT, data_dir, out_root, run_main

SKIP_SUFFIXES = (".safetensors", ".pt", ".bin", ".tmp")
# Saved answers a finished run has (main test 104 prompts, secondary test 70), for the printed overview only.
EXPECTED = {("qwen3_8b__base", "V1C"): 104, ("qwen3_8b__base", "V1"): 104, ("qwen3_4b_2507__base", "V2C"): 174,
            **{(f"qwen3_4b_2507__sft_s{s}", "V2C"): 174 for s in (1, 2, 3)},
            **{(f"qwen3_4b_2507__p4sft_s{s}", "V2C"): 104 for s in (1, 2, 3)}}


def count_answers(p):
    n = 0
    with open(p, encoding="utf-8", errors="replace") as fh:
        for l in fh:
            try:
                d = json.loads(l)
            except Exception:
                continue
            if isinstance(d, dict) and d.get("output") is not None and d.get("error") is None:
                n += 1
    return n


def overview(res):
    """Lines (Russian) on the saved answers and the fine-tuning logs below results/ (and results/<backend>/)."""
    out = []
    for base in [res] + [p for p in sorted(res.iterdir()) if p.is_dir() and p.name in ("mock", "tiny")]:
        label = "" if base == res else f"[{base.name}] "
        for f in sorted(base.glob("raw/*/*.jsonl")):
            if f.name.endswith(".errors.jsonl") or "__old_" in f.name:
                continue
            n = count_answers(f)
            exp = EXPECTED.get((f.parent.name, f.stem))
            word = "" if exp is None else (" - готово" if n >= exp else f" - НЕ ВСЁ (нужно {exp})")
            out.append(f"  {label}{f.parent.name} {f.stem}: {n} ответов{word}")
        for f in sorted(base.glob("train/*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                word = "закончено" if d.get("finished") else f"НЕ закончено ({len(d.get('steps', []))} из {d.get('n_optimizer_steps')} шагов)"
            except Exception as e:
                word = f"журнал не читается ({type(e).__name__})"
            out.append(f"  {label}дообучение {f.stem}: {word}")
    return out


def main():
    res = out_root() / "results"
    res.mkdir(parents=True, exist_ok=True)
    name = out_root() / f"p7_results_{time.strftime('%Y%m%d_%H%M')}.zip"
    n = 0
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(res.rglob("*")):
            if f.is_file() and "hf_cache" not in f.parts and not f.name.endswith(SKIP_SUFFIXES):
                z.write(f, f.relative_to(out_root()).as_posix()); n += 1
        for f in (ROOT / "P7_COMMIT.txt", ROOT / "PACKAGE_INFO.txt", ROOT / "config" / "p7_config.json", data_dir() / "MANIFEST.json"):
            if f.is_file():
                z.write(f, f.relative_to(ROOT).as_posix() if f.is_relative_to(ROOT) else f.name); n += 1
    print("Что сохранено:")
    for line in overview(res) or ["  ничего (смотрите results/logs и transcript)"]:
        print(line)
    print(f"ГОТОВО: {name.name} ({n} файлов). Отправьте этот архив на Mac.")


if __name__ == "__main__":
    run_main(main, "pack_p7")
