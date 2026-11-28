"""Last step: zips results/ (logs, raw outputs, run manifests, env.json; no adapter weights, no model cache) with the
package's P6_COMMIT.txt, config and data manifest into p6_results_<time>.zip in the package folder."""
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # works also under PYTHONSAFEPATH

import time, zipfile
from common import ROOT, data_dir, out_root


def main():
    res = out_root() / "results"
    name = out_root() / f"p6_results_{time.strftime('%Y%m%d_%H%M')}.zip"
    n = 0
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(res.rglob("*")):
            if f.is_file() and "hf_cache" not in f.parts and not f.name.endswith(".safetensors"):
                z.write(f, f.relative_to(out_root()).as_posix()); n += 1
        for f in (ROOT / "P6_COMMIT.txt", ROOT / "PACKAGE_INFO.txt", ROOT / "config" / "p6_config.json", data_dir() / "MANIFEST.json"):
            if f.is_file():
                z.write(f, f.relative_to(ROOT).as_posix() if f.is_relative_to(ROOT) else f.name); n += 1
    print(f"ГОТОВО: {name.name} ({n} файлов). Отправьте этот архив на Mac.")


if __name__ == "__main__":
    main()
