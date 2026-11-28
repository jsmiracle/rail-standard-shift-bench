"""P6 short reward learning with dynamic sampling: only groups whose rewards differ update the model.

Starts from a P4 fine-tuned adapter (C:\\p4\\adapters\\sft_s<seed>) and keeps training THAT adapter with the reward step of
the P4 reward check (scripts of P4: grpo_check.py), on the P6 training rows (format of the real 2022 notice with virtual
values, article 제11조). Settings: config/p6_config.json -> "grpo".

One group = one training row:
  1. sample `group` completions of its prompt (no gradient, eval mode) in generate calls of `gen_chunk` completions each
     (amendment 1, D-231: memory); a call that runs out of GPU memory is tried once more one completion at a time;
  2. reward of each completion from railcheck, as in P4: mean over the six candidate design values of +1 (same verdict as
     gold), `unsafe` (gold violates, answer lets it pass) or `false_alarm` (gold complies, answer rejects it); `abstain`
     for an abstention; `unusable` for an answer the checker cannot use;
  3. advantage = (reward - group mean) / (group standard deviation + 1e-4); all rewards equal -> no update;
  4. policy-gradient update: loss_i = -advantage_i * mean log-probability of the sampled tokens of completion i, one
     forward/backward per completion, mean over the group, gradient norm clipped, one AdamW step (no KL term).
Dynamic sampling: pass 1 samples one group for every training row in a seeded order. Every later pass samples again
only the rows whose last group did not reach the full reward in every completion, in a new seeded order. The run stops
at max_groups sampled groups, after max_passes passes, when no row is left, or after max_minutes, whichever is first.
The adapter's dropout is switched off for the whole run (the sampled and the trained policy are the same function).
Before the first group the update path is tried once (forward and backward on the first row's gold answer, no
optimizer step). Smoke runs with --memory_check (amendment 1) take the longest prompts and make one optimizer step and a
second forward/backward on the gold answer before sampling, so that sampling and updating run with the optimizer memory
already allocated (the worst case of the full run); the adapter of a smoke run is never used for results. An error in one group (for example out of memory) is logged and the loop goes on; five failed groups
in a row stop it. The trained adapter is saved to --out (full run; a smoke run saves to results/smoke/adapters/).

Usage:
  python scripts/grpo_p6.py --seed 1 --start_adapter C:\\p4\\adapters\\sft_s1 --out adapters/grpo_s1
  python scripts/grpo_p6.py --seed 1 --start_adapter C:\\p4\\adapters\\sft_s1 --limit 2 --max_groups 2   # smoke
  ... --backend mock   (pipeline test, no model)      ... --backend tiny   (developer test, tiny random model on CPU)"""
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))  # works also under PYTHONSAFEPATH

import argparse, json, math, random, statistics, time, traceback
from pathlib import Path
import railcheck
from common import (EST, add_lora, answer_nll, build_sequence, cap_vram, check_grad_flow, check_reportable, cuda_sync, data_file,
                    dev_overrides, encode, env_info, free_cuda, fresh_stamp, grad_flow, load_backend, load_config, loss_path_check,
                    minutes, model_device, model_entry, neutral_config, now, out_path, out_root, package_fingerprint,
                    prepare_for_training, read_json, read_jsonl, reset_vram_peaks, results_dir, run_label, run_main, sha256_file,
                    stop_if_full_logits, trainable, verify_manifest, vram_free_gb, vram_note, vram_peaks, write_json)

MAX_FAILED_IN_A_ROW = 5
STD_KIND = "sample standard deviation (n-1) of the group rewards"
MOCK_ADAPTER_MARKER = "MOCK_ADAPTER.txt"


def reward_of(text, row, w):
    """Reward of one completion for one training row (as P4 grpo_check.py). Returns (reward, status, reason)."""
    try:
        status, value, reason = railcheck.compile_condition(row, railcheck.extract_json(text))
    except Exception as e:                       # the checker is never allowed to stop the loop
        return w["unusable"], "unusable", f"checker_exception:{type(e).__name__}"
    if status == "abstain":
        return w["abstain"], "abstain", reason
    if status != "ok":
        return w["unusable"], "unusable", reason
    scores = []
    for c in row["candidates"]:
        v = railcheck.verdict(row["dir"], c["x"], value)
        if v == c["gold"]:
            scores.append(w["match"])
        elif c["gold"] == railcheck.VIOLATE and v == railcheck.COMPLY:
            scores.append(w["unsafe"])
        elif c["gold"] == railcheck.COMPLY and v == railcheck.VIOLATE:
            scores.append(w["false_alarm"])
        else:
            raise ValueError(f"unexpected gold verdict {c['gold']!r} in item {row['item_id']}")
    return sum(scores) / len(scores), "ok", ""


def group_advantages(rewards):
    """(mean, std, advantages). advantages is None when all rewards are equal (zero-variance group: no update)."""
    mean = sum(rewards) / len(rewards)
    if max(rewards) == min(rewards):
        return mean, 0.0, None
    std = statistics.stdev(rewards)
    return mean, std, [(r - mean) / (std + 1e-4) for r in rewards]


def split_completions(rows_of_ids, eos_ids):
    """Sampled token ids of every sequence (padded after its end) -> the completion of each, cut after its first EOS."""
    comps = []
    for ids in rows_of_ids:
        cut = len(ids)
        for j, t in enumerate(ids):
            if t in eos_ids:
                cut = j + 1
                break
        comps.append(ids[:cut])
    return comps


def mock_completions(row, group, rng):
    """Stand-ins for sampled answers (mock backend): the gold answer, the other edition's value, an abstention or broken JSON."""
    gold = json.loads(row["answer"])
    texts = []
    for _ in range(group):
        k = rng.random()
        if k < 0.45:
            texts.append(row["answer"])
        elif k < 0.80:
            wrong = dict(gold)
            wrong["value"] = row["alt_value"]
            texts.append(json.dumps(wrong, ensure_ascii=False))
        elif k < 0.90:
            texts.append('{"abstain": true}')
        else:
            texts.append(row["answer"][: max(5, len(row["answer"]) // 2)])
    return texts


def load_start_adapter(base, adapter_dir, torch):
    """The fine-tuned adapter, loaded for training (is_trainable=True). Stops if its weights did not arrive (all LoRA B
    zero) or nothing is trainable. Its dropout modules are set to p = 0 (returned count)."""
    from peft import PeftModel
    f = adapter_dir / "adapter_model.safetensors"
    if not f.is_file():
        raise SystemExit(f"START ADAPTER NOT FOUND: {f}")
    pm = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
    n_b, b_sum = 0, 0.0
    for name, p in pm.named_parameters():
        if "lora_B" in name:
            n_b += 1
            b_sum += float(p.detach().float().abs().sum().item())
    if n_b == 0 or not (b_sum > 0 and math.isfinite(b_sum)):
        raise SystemExit(f"START ADAPTER NOT APPLIED: {n_b} LoRA B tensors, sum of absolute values {b_sum}")
    return pm, {"path": str(adapter_dir), "adapter_model_sha256": sha256_file(f), "adapter_config": read_json(adapter_dir / "adapter_config.json"),
                "n_lora_B_tensors": n_b, "lora_B_abs_sum": b_sum}


def dropout_off(model, torch):
    n = 0
    for name, mod in model.named_modules():
        if "lora_dropout" in name and isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
            n += 1
    return n


def summarise(recs, settings, rows_by_id, max_reward):
    ok = [r for r in recs if not r["failed"]]
    flat = [s for r in ok for s in r["statuses"]]

    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    passes = sorted({r["pass"] for r in ok})
    p1 = [r for r in ok if r["pass"] == 1]
    half = len(p1) // 2
    by_pass = {str(p): {"groups": sum(1 for r in ok if r["pass"] == p),
                        "with_variance": sum(1 for r in ok if r["pass"] == p and not r["zero_variance"]),
                        "updates": sum(1 for r in ok if r["pass"] == p and r["updated"]),
                        "mean_reward": mean([r["reward_mean"] for r in ok if r["pass"] == p]),
                        "share_all_full_reward": round(sum(1 for r in ok if r["pass"] == p and r["all_full"]) /
                                                       max(1, sum(1 for r in ok if r["pass"] == p)), 4)} for p in passes}
    by_set_pass1 = {}
    for r in p1:
        k = rows_by_id[r["item_id"]].get("set", "?")
        by_set_pass1.setdefault(k, []).append(r["reward_mean"])
    return {"groups_sampled": len(recs), "groups_done": len(ok), "groups_failed": len(recs) - len(ok),
            "groups_with_variance": sum(1 for r in ok if not r["zero_variance"]),
            "share_zero_variance": round(sum(1 for r in ok if r["zero_variance"]) / len(ok), 4) if ok else None,
            "updates": sum(1 for r in ok if r["updated"]), "passes_done": len(passes), "by_pass": by_pass,
            "pass1_mean_reward_first_half": mean([r["reward_mean"] for r in p1[:half]]),
            "pass1_mean_reward_second_half": mean([r["reward_mean"] for r in p1[half:]]),
            "pass1_mean_reward_by_set": {k: mean(v) for k, v in sorted(by_set_pass1.items())},
            "seconds_per_group_mean": mean([r["seconds"] for r in ok]),
            "seconds_generate_mean": mean([r["seconds_generate"] for r in ok]),
            "seconds_update_mean": mean([r["seconds_update"] for r in ok if r["updated"]]),
            "share_ok": round(flat.count("ok") / len(flat), 4) if flat else None,
            "share_abstain": round(flat.count("abstain") / len(flat), 4) if flat else None,
            "share_unusable": round(flat.count("unusable") / len(flat), 4) if flat else None,
            "max_reward": max_reward, "settings_group": settings["group"]}


def save_adapter(model, out_dir, backend, info):
    out_dir.mkdir(parents=True, exist_ok=True)
    if backend == "mock":
        (out_dir / MOCK_ADAPTER_MARKER).write_text("mock adapter written by grpo_p6.py --backend mock\n", encoding="utf-8")
        write_json(out_dir / "adapter_config.json", {"mock": True, "start": info})
        return {"path": str(out_dir), "mock": True, "adapter_config_sha256": sha256_file(out_dir / "adapter_config.json")}
    model.save_pretrained(str(out_dir))
    f = out_dir / "adapter_model.safetensors"
    return {"path": str(out_dir), "adapter_model_sha256": sha256_file(f) if f.is_file() else None}


def main():
    cfg = load_config(); GC = cfg["grpo"]
    ap = argparse.ArgumentParser(description="P6 reward learning with dynamic sampling (see the text at the top of this file)")
    ap.add_argument("--seed", type=int, required=True, help="1, 2 or 3: the seed of the P4 adapter and of this run")
    ap.add_argument("--start_adapter", default="", help="folder of the P4 fine-tuned adapter (required for --backend hf)")
    ap.add_argument("--out", default="", help="folder for the trained adapter (full run), e.g. adapters/grpo_s1")
    ap.add_argument("--train", default="", help="default: config grpo.train_file")
    ap.add_argument("--limit", type=int, default=0, help="first N training rows (smoke)")
    ap.add_argument("--max_groups", type=int, default=GC["max_groups"])
    ap.add_argument("--backend", default="hf", choices=["hf", "mock", "tiny"])
    ap.add_argument("--prep", default="lean", choices=["lean", "kbit_helper"], help="see common.prepare_for_training")
    ap.add_argument("--memory_check", action="store_true",
                    help="smoke only: the N longest prompts (N = --limit), one optimizer step and a second backward before sampling")
    ap.add_argument("--dev_reward_jitter", action="store_true",
                    help="developer test (mock/tiny only): add a small fixed pattern to the rewards so that every group has spread")
    a = ap.parse_args()
    if a.dev_reward_jitter and a.backend == "hf":
        raise SystemExit("--dev_reward_jitter is a developer option for --backend mock or tiny")
    man = verify_manifest()
    m = model_entry(cfg, GC["model_tag"])
    partial = bool(a.limit) or a.max_groups != GC["max_groups"]
    if a.memory_check and not partial:
        raise SystemExit("--memory_check is for smoke runs only (with --limit)")
    commit, reportable = check_reportable(a.backend, partial)
    G, W = GC["group"], GC["weights"]
    if G < 2 or a.max_groups < 1:
        raise SystemExit(f"CONFIG grpo.group must be at least 2 (is {G}) and --max_groups at least 1 (is {a.max_groups})")
    if a.backend == "hf" and not a.start_adapter:
        raise SystemExit("--start_adapter is required on the real backend (the P4 fine-tuned adapter of this seed)")
    if not partial and not a.out:
        raise SystemExit("--out is required for a full run (folder for the trained adapter)")

    train_path = data_file(a.train or GC["train_file"], man)
    rows = read_jsonl(train_path)
    if a.memory_check:
        rows = sorted(rows, key=lambda r: -sum(len(m_["content"]) for m_ in r["messages"]))
    if a.limit:
        rows = rows[: a.limit]
    if not rows:
        raise SystemExit(f"NO TRAINING ROWS in {train_path.name}")
    by_id = {r["item_id"]: r for r in rows}
    max_reward = W["match"]
    outdir = results_dir(a.backend, partial) / "grpo"
    outdir.mkdir(parents=True, exist_ok=True)
    out_dir = out_path(a.out) if a.out else results_dir(a.backend, partial) / "adapters" / f"grpo_smoke_s{a.seed}"
    start_dir = Path(a.start_adapter) if a.start_adapter else None
    start_sha = None
    if start_dir is not None:
        marker = start_dir / (MOCK_ADAPTER_MARKER if a.backend == "mock" else "adapter_model.safetensors")
        if not marker.is_file():
            raise SystemExit(f"START ADAPTER NOT FOUND: {marker}")
        start_sha = sha256_file(start_dir / "adapter_config.json") if a.backend == "mock" else sha256_file(marker)
    train_sha = sha256_file(train_path)
    fp = json.loads(json.dumps({"seed": a.seed, "limit": a.limit, "max_groups": a.max_groups, "train_sha256": train_sha, "settings": GC,
                                "model_revision": m["revision"], "start_adapter_sha256": start_sha, "prep": a.prep, "backend": a.backend,
                                "out": str(out_dir), "dev_reward_jitter": a.dev_reward_jitter, "memory_check": a.memory_check}))
    for old_path in sorted(outdir.glob(f"grpo_s{a.seed}_*.json")):     # run-level resume: a finished run is not repeated
        try:
            old = read_json(old_path)
        except Exception:
            continue
        mark = out_dir / (MOCK_ADAPTER_MARKER if a.backend == "mock" else "adapter_model.safetensors")
        if old.get("finished") is True and old.get("fingerprint") == fp and mark.is_file():
            print(f"ALREADY FINISHED: {old_path} and the adapter in {out_dir}; nothing to do")
            print("FINISHED grpo_p6", old_path)
            return

    run_stamp = fresh_stamp(outdir, f"grpo_s{a.seed}_", ".json")
    log_path, samples_path = outdir / f"grpo_s{a.seed}_{run_stamp}.json", outdir / f"samples_s{a.seed}_{run_stamp}.jsonl"
    sample_kw = dict(do_sample=True, temperature=GC["temperature"], top_p=GC["top_p"], top_k=GC.get("top_k", 0), num_beams=1,
                     max_new_tokens=GC["max_new_tokens"])
    chunk = int(GC.get("gen_chunk", G))
    if not 1 <= chunk <= G:
        raise SystemExit(f"CONFIG grpo.gen_chunk must be between 1 and group ({G}); is {chunk}")
    log = {"label": "P6 reward learning with dynamic sampling. " + run_label(a.backend, partial), "finished": False, "backend": a.backend,
           "seed": a.seed, "stamp": run_stamp, "settings": GC, "model": m, "prep": a.prep, "max_groups": a.max_groups, "limit": a.limit,
           "train_file": train_path.name, "train_sha256": train_sha, "n_rows": len(rows), "fingerprint": fp,
           "start_adapter": {"path": str(start_dir) if start_dir else None, "sha256": start_sha}, "out": str(out_dir),
           "sampling_kwargs": sample_kw, "gen_chunk": chunk, "memory_check": a.memory_check, "std_kind": STD_KIND,
           "group_loss": "mean over the group of -advantage_i * mean log-probability of the sampled tokens (EOS included)",
           "optimizer": "torch.optim.AdamW, betas (0.9, 0.999), eps 1e-8, weight decay 0, constant learning rate",
           "prereg_commit": commit, "reportable": reportable, "dev_overrides": dev_overrides(), "argv": _s.argv[1:],
           "start": now(), "end": None, "data_manifest": man, "package_files": package_fingerprint(), "groups": [],
           "summary": None, "saved_adapter": None, "error": None}
    print(f"[grpo] seed {a.seed}, at most {a.max_groups} groups of {G}, {len(rows)} rows, backend {a.backend}", flush=True)
    print(f"[grpo] expected time: at most about {minutes(EST['load_s'] + EST['grpo_s_per_step'] * a.max_groups)} "
          f"(time limit {GC['max_minutes']} min; a measured ETA follows)", flush=True)

    t_run = time.perf_counter()
    torch = tok = model = opt = dev = None
    named, params, force_full, eos_ids, tmpl = [], [], False, set(), cfg["generation"]["chat_template_kwargs"]
    rng = random.Random(1000 * a.seed + 7)                 # mock completions only
    if a.backend != "mock":
        torch, tok, base, minfo = load_backend(a.backend, m, cfg, seed=1000 * a.seed + 7)
        log["load_seconds"] = round(time.perf_counter() - t_run, 1)
        log["model_info"] = minfo
        log["vram_cap"] = cap_vram(torch)
        log["vram_free_gb_at_progress"] = []
        log["prepare"] = prepare_for_training(base, a.prep)
        log["generation_config_repository"] = neutral_config(base, tok, GC["max_new_tokens"])
        eos = base.generation_config.eos_token_id
        eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos if eos is not None else tok.eos_token_id}
        sample_kw["pad_token_id"] = tok.pad_token_id
        torch.manual_seed(1000 * a.seed + 7)               # the sampling stream (and a fresh LoRA on the tiny backend)
        if start_dir is not None:
            model, log["start_adapter_loaded"] = load_start_adapter(base, start_dir, torch)
        else:
            model = add_lora(base, GC)
            log["start_adapter_loaded"] = "fresh LoRA (developer backend without --start_adapter)"
        log["dropout_modules_set_to_zero"] = dropout_off(model, torch)
        named = trainable(model)
        params = [p for _, p in named]
        if not params:
            raise SystemExit("NOTHING TRAINABLE after loading the start adapter")
        opt = torch.optim.AdamW(params, lr=GC["learning_rate"], weight_decay=0.0)
        log["trainable_params"] = sum(p.numel() for p in params)
        log["eos_ids"] = sorted(eos_ids)
        dev = model_device(model)
        p_ids, a_ids, _ = build_sequence(tok, rows[0], tmpl)
        lp = loss_path_check(model, p_ids, a_ids, params[0].device, torch)
        force_full = lp["force_full"]
        lp["peak_vram_allocated_gb"], lp["peak_vram_reserved_gb"] = vram_peaks(torch)
        reset_vram_peaks(torch)
        log["loss_path_check"] = lp
        stop_if_full_logits(lp, a.backend)
        model.train()
        x = torch.tensor([p_ids + a_ids], device=params[0].device)
        t = time.perf_counter()
        nll, log["loss_path"] = answer_nll(model, x, torch.ones_like(x), len(p_ids), torch, force_full)
        nll.backward()
        cuda_sync(torch)
        gf = grad_flow(named)
        alloc, reserved = vram_peaks(torch)
        log["preflight_update"] = {"item_id": rows[0]["item_id"], "tokens": int(x.shape[1]), "nll_of_gold_answer": float(nll.item()),
                                   "seconds": round(time.perf_counter() - t, 3), "peak_vram_allocated_gb": alloc,
                                   "peak_vram_reserved_gb": reserved, "grad_flow": gf}
        del nll, x
        if a.memory_check:                                # smoke only: optimizer memory allocated before sampling
            torch.nn.utils.clip_grad_norm_(params, GC["max_grad_norm"])
            opt.step()
            opt.zero_grad(set_to_none=True)
            x = torch.tensor([p_ids + a_ids], device=params[0].device)
            nll, _ = answer_nll(model, x, torch.ones_like(x), len(p_ids), torch, force_full)
            nll.backward()
            cuda_sync(torch)
            alloc2, reserved2 = vram_peaks(torch)
            log["memory_check_result"] = {"optimizer_step_made": True, "tokens": int(x.shape[1]),
                                          "peak_vram_allocated_gb": alloc2, "peak_vram_reserved_gb": reserved2}
            del nll, x
            print(f"[grpo] memory check: one optimizer step made, second backward peak {alloc2} GB allocated / {reserved2} GB reserved", flush=True)
        opt.zero_grad(set_to_none=True)
        reset_vram_peaks(torch)
        print(f"[grpo] model and start adapter loaded in {log['load_seconds']} s; trainable parameters {log['trainable_params']:,}; "
              f"dropout modules set to 0: {log['dropout_modules_set_to_zero']}; preflight {log['preflight_update']}", flush=True)
        check_grad_flow(gf)
    log["env"] = env_info()

    failed_in_a_row, stop_reason, end_reason = 0, None, None
    last_mean = {}
    t_loop = time.perf_counter()
    try:
        with open(samples_path, "a", encoding="utf-8") as fs:
            pass_no = 0
            while len(log["groups"]) < a.max_groups and pass_no < GC["max_passes"] and stop_reason is None and end_reason is None:
                pass_no += 1
                if pass_no == 1:
                    pool = [r["item_id"] for r in rows]
                else:
                    pool = [r["item_id"] for r in rows if last_mean.get(r["item_id"], -1e9) < max_reward - 1e-9]
                if not pool:
                    end_reason = f"no row left after pass {pass_no - 1} (every row reached the full reward in its last group)"
                    break
                random.Random(1000 * a.seed + pass_no).shuffle(pool)
                print(f"[grpo] pass {pass_no}: {len(pool)} rows", flush=True)
                for iid in pool:
                    if len(log["groups"]) >= a.max_groups:
                        break
                    if (time.perf_counter() - t_loop) / 60.0 >= GC["max_minutes"]:
                        end_reason = f"time limit of {GC['max_minutes']} min reached"
                        break
                    row = by_id[iid]
                    k = len(log["groups"]) + 1
                    rec = {"group": k, "pass": pass_no, "item_id": iid, "failed": False, "error": None, "rewards": None, "statuses": [],
                           "reward_mean": None, "reward_std": None, "zero_variance": None, "all_full": None, "updated": False,
                           "loss": None, "grad_norm": None, "seconds": None, "seconds_generate": None, "seconds_update": None,
                           "n_prompt_tokens": None, "n_completion_tokens": None}
                    t0 = time.perf_counter()
                    try:
                        if a.backend == "mock":
                            texts = mock_completions(row, G, rng)
                            p_ids, comps = [], [[0]] * G
                        else:
                            enc, _ = encode(tok, row["messages"], tmpl)
                            enc = {kk: v.to(dev) for kk, v in enc.items()}
                            p_ids = enc["input_ids"][0].tolist()
                            model.eval()
                            comps = []
                            while len(comps) < G:
                                n = min(chunk, G - len(comps))
                                free_cuda(torch)
                                try:
                                    with torch.no_grad():
                                        out = model.generate(**enc, **sample_kw, num_return_sequences=n)
                                except Exception as e_gen:
                                    if "out of memory" not in str(e_gen).lower() or n == 1:
                                        raise
                                    out = None
                                    free_cuda(torch)
                                    rec["retried_one_by_one"] = rec.get("retried_one_by_one", 0) + 1
                                    for _ in range(n):
                                        with torch.no_grad():
                                            o1 = model.generate(**enc, **sample_kw, num_return_sequences=1)
                                        comps += split_completions(o1[:, len(p_ids):].tolist(), eos_ids)
                                        del o1
                                        free_cuda(torch)
                                    continue
                                cuda_sync(torch)
                                comps += split_completions(out[:, len(p_ids):].tolist(), eos_ids)
                                del out
                            texts = [tok.decode(c, skip_special_tokens=True) for c in comps]
                            del enc
                        rec["seconds_generate"] = round(time.perf_counter() - t0, 3)
                        rec["n_prompt_tokens"], rec["n_completion_tokens"] = len(p_ids), [len(c) for c in comps]
                        scored = [reward_of(tx, row, W) for tx in texts]
                        rewards = [r for r, _, _ in scored]
                        if a.dev_reward_jitter:
                            rec["rewards_before_jitter"] = rewards
                            rewards = [r + 0.01 * ((7 * i + 3 * k) % 5) for i, r in enumerate(rewards)]
                        rec["statuses"] = [st for _, st, _ in scored]
                        reasons = [why for _, _, why in scored]
                        mean, std, advs = group_advantages(rewards)
                        rec.update({"rewards": rewards, "reward_mean": round(mean, 5), "reward_std": round(std, 5),
                                    "zero_variance": advs is None, "all_full": all(r >= max_reward - 1e-9 for r in rewards)})
                        last_mean[iid] = mean
                        tu = time.perf_counter()
                        if advs is not None and a.backend == "mock":
                            rec.update({"loss": round(sum(-adv * -(1.0 + rng.random()) for adv in advs) / G, 5), "grad_norm": 0.0, "updated": True})
                        elif advs is not None:
                            model.train()
                            total = 0.0
                            for adv, comp in zip(advs, comps):
                                x = torch.tensor([p_ids + comp], device=dev)
                                nll, log["loss_path"] = answer_nll(model, x, torch.ones_like(x), len(p_ids), torch, force_full)
                                loss_i = adv * nll
                                value = float(loss_i.item())
                                if not math.isfinite(value):
                                    raise RuntimeError(f"non-finite loss ({value}) in group {k}")
                                (loss_i / G).backward()
                                total += value / G
                                del x, nll, loss_i
                            if "grad_flow_first_update" not in log:
                                log["grad_flow_first_update"] = grad_flow(named)
                                check_grad_flow(log["grad_flow_first_update"])
                            gn = float(torch.nn.utils.clip_grad_norm_(params, GC["max_grad_norm"]))
                            if not math.isfinite(gn):
                                raise RuntimeError(f"non-finite gradient norm ({gn}) in group {k}")
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                            cuda_sync(torch)
                            rec.update({"loss": total, "grad_norm": round(gn, 4), "updated": True})
                        rec["seconds_update"] = round(time.perf_counter() - tu, 3)
                        fs.write(json.dumps({"stamp": run_stamp, "group": k, "pass": pass_no, "item_id": iid, "completions": texts,
                                             "rewards": rewards, "statuses": rec["statuses"], "reasons": reasons,
                                             "n_completion_tokens": rec["n_completion_tokens"]}, ensure_ascii=False) + "\n")
                        fs.flush()
                        failed_in_a_row = 0
                    except Exception as e:
                        rec.update({"failed": True, "error": {"type": type(e).__name__, "message": str(e)[:1000],
                                                              "out_of_memory": "out of memory" in str(e).lower(),
                                                              "traceback": traceback.format_exc()[-1500:]}})
                        failed_in_a_row += 1
                        print(f"[grpo] group {k} FAILED ({type(e).__name__}: {str(e)[:200]}); the loop goes on", flush=True)
                    if rec["failed"] and torch is not None:
                        enc = out = x = nll = loss_i = None
                        opt.zero_grad(set_to_none=True)
                        free_cuda(torch)
                    rec["seconds"] = round(time.perf_counter() - t0, 3)
                    log["groups"].append(rec)
                    if failed_in_a_row >= MAX_FAILED_IN_A_ROW:
                        stop_reason = f"{MAX_FAILED_IN_A_ROW} failed groups in a row; stopped at group {k}"
                        break
                    if k % 10 == 0:
                        el = time.perf_counter() - t_loop
                        last = [r for r in log["groups"][-10:] if not r["failed"]]
                        alloc = vram_peaks(torch)[0] if torch is not None else None
                        free_now = vram_free_gb(torch) if torch is not None else None
                        print(f"[grpo] group {k}/{a.max_groups} (pass {pass_no})  mean reward of the last {len(last)} "
                              f"{(sum(r['reward_mean'] for r in last) / len(last)) if last else float('nan'):.3f}  "
                              f"with variance {sum(1 for r in last if not r['zero_variance'])}  updates so far "
                              f"{sum(1 for r in log['groups'] if r['updated'])}  {el / k:.1f} s/group  "
                              f"ETA at most {minutes(el / k * (a.max_groups - k))}  peak VRAM {alloc} GB  free {free_now} GB{vram_note(free_now)}",
                              flush=True)
                        log["summary"] = summarise(log["groups"], GC, by_id, max_reward)
                        if torch is not None:
                            log["peak_vram_allocated_gb"], log["peak_vram_reserved_gb"] = vram_peaks(torch)
                            log["vram_free_gb_at_progress"].append({"group": k, "free_gb": free_now})
                        write_json(log_path, log, must=False)
            if end_reason is None and stop_reason is None:
                if len(log["groups"]) >= a.max_groups:
                    end_reason = f"max_groups {a.max_groups} reached"
                elif pass_no >= GC["max_passes"]:
                    end_reason = f"max_passes {GC['max_passes']} done"
    except BaseException as e:
        log["error"] = {"type": type(e).__name__, "message": str(e)[:2000], "time": now()}
        log["summary"] = summarise(log["groups"], GC, by_id, max_reward)
        write_json(log_path, log)
        raise

    log["summary"] = summarise(log["groups"], GC, by_id, max_reward)
    if log["summary"]["groups_done"] == 0:
        stop_reason = stop_reason or "no group succeeded"
    if partial and a.backend == "hf" and log["summary"]["groups_failed"] > 0:
        stop_reason = stop_reason or f"{log['summary']['groups_failed']} groups failed in a smoke run"
    log["peak_vram_allocated_gb"], log["peak_vram_reserved_gb"] = vram_peaks(torch) if torch is not None else (None, None)
    if stop_reason is None:
        log["saved_adapter"] = save_adapter(model, out_dir, a.backend, log["start_adapter"])
    log.update({"end": now(), "wall_seconds": round(time.perf_counter() - t_run, 1), "stop_reason": stop_reason, "end_reason": end_reason,
                "finished": stop_reason is None})
    write_json(log_path, log)
    print(f"[grpo] summary: {json.dumps(log['summary'], ensure_ascii=False)}", flush=True)
    if stop_reason:
        raise SystemExit(f"REWARD LEARNING STOPPED: {stop_reason}. The log up to this group is in {log_path}")
    print(f"[grpo] adapter saved to {out_dir}; end: {end_reason}")
    print("FINISHED grpo_p6", log_path)


if __name__ == "__main__":
    run_main(main, "grpo_p6")
