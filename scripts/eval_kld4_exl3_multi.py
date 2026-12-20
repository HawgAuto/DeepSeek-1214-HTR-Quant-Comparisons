#!/usr/bin/env python3
"""Back-to-back apples-to-apples KLD4 evaluation of:
  1) vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw  (strict subset of tekosML EXL3 tensors!)
  2) tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw

Both evaluated on the frozen HTR 6-domain disjoint eval set (eval_6domain_disjoint.npz, 196,608 tokens,
full-vocab fp64 KL against official FP8/FP4 deepseek-ai/DeepSeek-V4.1-Flash-1214) with official FP8 Engram
in a SINGLE 8x A100-SXM4-80GB (TP=8) process reusing cached teacher_hidden.pt.
"""
import datetime, gc, hashlib, json, math, os, re, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

W = "/workspace/dsv41-htr-w11"
sys.path.insert(0, W)
sys.path.insert(0, f"{W}/kld4")
import eval_kld3 as k3
import eval_kld4 as k4
import eval_kld4_mia_exl3 as mia
import model as m_mod
from model import ModelArgs, Transformer
from htr import dsv41

os.environ["EXL3_INT8_PREFILL"] = "0"
from exllamav3.modules.quant.exl3 import LinearEXL3

OUT = Path(f"{W}/kld4")
DEADLINE_EPOCH = float(os.environ.get("MULTI_DEADLINE_EPOCH", "0"))
MAX_PASS_S = float(os.environ.get("MULTI_MAX_PASS_S", "45.0"))
SKIP_SECOND_MIN_REM_S = 6 * 60
HEAD_CHUNK = k4.HEAD_CHUNK

MODELS = [
    dict(
        tag="vcruz305_sage_rexl3_155",
        repo="vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw",
        model_dir=f"{W}/vcruz305-sage-155",
        quant_format="SAGE-REXL3 / EXL3 mul1 (1.55 bpw, native FP8/BF16 wq_a/wkv/wo_a/indexer/compressor)",
        check_dense_prefix="layers.0.attn.wq_b",
        check_non_exl3_fp8="layers.0.attn.wq_a",
    ),
    dict(
        tag="tekosml_exl3_160",
        repo="tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw",
        model_dir=f"{W}/tekosml-exl3-160",
        quant_format="EXL3 v1.7.4 mul1 (exl3-next v2, 1.58/1.60 bpw)",
        check_dense_prefix="layers.0.attn.wq_a",
        check_non_exl3_fp8=None,
    ),
]


def log(rank, *a):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _norm_pref(pref: str) -> str:
    return pref[6:] if pref.startswith("model.") else pref


def _is_ignored_prefix(pref: str) -> bool:
    p = _norm_pref(pref)
    return p.startswith(("mtp.", "vision.", "aligner.", "image_"))


def _resolve_dense_module(net: Transformer, norm_pref: str):
    """Map normalized prefix (e.g. 'layers.0.attn.wq_b') to (module, preserve_fp32, mode, extra)."""
    if norm_pref == "head":
        return net.head, True, "slice0", None
    m = re.fullmatch(r"layers\.(\d+)\.(.+)", norm_pref)
    if not m:
        raise ValueError(f"Unexpected dense EXL3 prefix: {norm_pref}")
    L = int(m.group(1))
    rest = m.group(2)
    layer = net.layers[L]
    if rest == "attn.wq_a":
        return layer.attn.wq_a, False, "full", None
    if rest == "attn.wkv":
        return layer.attn.wkv, False, "full", None
    if rest == "attn.wq_b":
        return layer.attn.wq_b, False, "slice0", None
    if rest == "attn.wo_b":
        return layer.attn.wo_b, False, "slice1", None
    if rest == "attn.indexer.wq_b":
        return layer.attn.indexer.wq_b, True, "slice0", None
    if rest == "attn.indexer.wk":
        return layer.attn.indexer.wk, True, "full", None
    if rest == "attn.compressor.wkv":
        return layer.attn.compressor.wkv, True, "full", None
    if rest == "attn.compressor.wgate":
        return layer.attn.compressor.wgate, True, "full", None
    if rest == "engram.wkv":
        return layer.engram.wkv, False, "full", None
    if rest == "ffn.shared_experts.w1":
        return layer.ffn.shared_experts.w1, False, "full", None
    if rest == "ffn.shared_experts.w2":
        return layer.ffn.shared_experts.w2, False, "full", None
    if rest == "ffn.shared_experts.w3":
        return layer.ffn.shared_experts.w3, False, "full", None
    ms = re.fullmatch(r"attn\.wo_a\.slice\.(\d+)", rest)
    if ms:
        return layer.attn.wo_a, False, "woa_slice", int(ms.group(1))
    raise ValueError(f"Unhandled dense EXL3 prefix: {norm_pref}")


def _teacher_weight_fp32(mod):
    w = mod.weight
    sc = getattr(mod, "scale", None)
    if sc is not None and w.dtype == torch.float8_e4m3fn:
        return dsv41.unpack_dsv41_fp8_dense(w, sc).float()
    return w.float()


def _install_dense(mod, pack, preserve_fp32, mode, rank, ws, dev, norm_pref):
    tr, suh, svh, mul1 = pack["trellis"], pack["suh"], pack["svh"], pack["mul1"]
    out_dtype = torch.float32 if preserve_fp32 else torch.bfloat16
    if mode == "full" or mode == "woa_slice":
        W = mia.reconstruct_exl3_to_out_in(tr, suh, svh, mul1, dev, out_dtype=out_dtype)
    elif mode == "slice0":
        p0 = mod.weight.shape[0]
        W = mia.reconstruct_exl3_to_out_in(
            tr, suh, svh, mul1, dev, out_dtype=out_dtype,
            col_start=rank * p0, col_end=(rank + 1) * p0,
        )
    elif mode == "slice1":
        W_full = mia.reconstruct_exl3_to_out_in(tr, suh, svh, mul1, dev, out_dtype=out_dtype)
        p1 = W_full.shape[1] // ws
        W = W_full[:, rank * p1 : (rank + 1) * p1].contiguous()
        del W_full
    else:
        raise ValueError(f"Unknown mode {mode} for {norm_pref}")
    if norm_pref == "head":
        assert W.shape == mod.weight.shape, f"head shape mismatch: {tuple(W.shape)} vs {tuple(mod.weight.shape)}"
        mod.weight = nn.Parameter(W.to(torch.float32).contiguous(), requires_grad=False)
    else:
        mia._set_linear(mod, W, preserve_fp32=preserve_fp32)
    del W


def verify_and_replace_indexed_exl3(
    net: Transformer,
    spec: dict,
    rank: int,
    ws: int,
    dev: torch.device,
    t_head: torch.Tensor,
    verify_teacher_dense: bool,
    scratch_w13: torch.Tensor,
    scratch_w2: torch.Tensor,
):
    """Generic index-driven shard-by-shard EXL3 loader using safe_open (opens each shard once)."""
    t0 = time.perf_counter()
    model_dir = spec["model_dir"]
    tag = spec["tag"]
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    assert os.path.exists(idx_path), f"Missing index: {idx_path}"
    wm = json.load(open(idx_path))["weight_map"]

    n_local = dsv41.DSV41_EXPERTS // ws
    e_start = rank * n_local
    e_end = e_start + n_local

    # Collect all text EXL3 prefixes relevant to this rank
    exp_re = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])$")
    needed_prefs = {}  # raw_pref -> (norm_pref, kind, info)
    needed_shards = set()
    for key, sh in wm.items():
        if not key.endswith(".trellis"):
            continue
        raw_pref = key[:-8]
        if _is_ignored_prefix(raw_pref):
            continue
        norm_pref = _norm_pref(raw_pref)
        me = exp_re.match(norm_pref)
        if me:
            L, e, proj = int(me.group(1)), int(me.group(2)), me.group(3)
            if e < e_start or e >= e_end:
                continue
            needed_prefs[raw_pref] = (norm_pref, "expert", (L, e, proj))
        else:
            mod, preserve_fp32, mode, extra = _resolve_dense_module(net, norm_pref)
            if mode == "woa_slice" and extra != rank:
                continue
            needed_prefs[raw_pref] = (norm_pref, "dense", (mod, preserve_fp32, mode))
        for suf in (".trellis", ".suh", ".svh", ".mul1"):
            needed_shards.add(wm[raw_pref + suf])

    needed_shards = sorted(needed_shards)
    log(rank, f"[{tag}] index mapped {len(needed_prefs)} EXL3 tensors/rank across {len(needed_shards)} shards")

    # ---- Pre-swap parity & teacher cosine-sim verification ----
    if verify_teacher_dense:
        # 1) LinearEXL3.get_weight_tensor().T parity on rank 0 across all unique K values seen in first/last shard
        if rank == 0:
            samples_k = {}
            probe_shards = sorted({needed_shards[0], needed_shards[-1]})
            for sh in probe_shards:
                with safe_open(os.path.join(model_dir, sh), framework="pt", device="cpu") as fh:
                    for k in fh.keys():
                        if not k.endswith(".trellis"):
                            continue
                        rp = k[:-8]
                        if _is_ignored_prefix(rp):
                            continue
                        tr = fh.get_tensor(k)
                        kv = mia._trellis_k(tr)
                        if kv not in samples_k:
                            # Gather all 4 tensors from index
                            pack = {}
                            for suf in ("trellis", "suh", "svh", "mul1"):
                                s_sh = wm[f"{rp}.{suf}"]
                                if s_sh == sh:
                                    pack[suf] = tr if suf == "trellis" else fh.get_tensor(f"{rp}.{suf}")
                                else:
                                    with safe_open(os.path.join(model_dir, s_sh), framework="pt", device="cpu") as fh2:
                                        pack[suf] = fh2.get_tensor(f"{rp}.{suf}")
                            samples_k[kv] = (rp, pack)
            for kv in sorted(samples_k.keys()):
                rp, pack = samples_k[kv]
                tr_d = pack["trellis"].to(dev)
                suh_d = pack["suh"].to(dev)
                svh_d = pack["svh"].to(dev)
                mul1_d = pack["mul1"].to(dev)
                lin = LinearEXL3(
                    config=None, in_features=suh_d.shape[0], out_features=svh_d.shape[0],
                    suh=suh_d, svh=svh_d, trellis=tr_d, mul1=mul1_d, key=rp,
                )
                ref = lin.get_weight_tensor().T.half()
                got = mia.reconstruct_exl3_to_out_in(tr_d, suh_d, svh_d, mul1_d, dev, out_dtype=torch.half)
                diff = (ref - got).abs().max().item()
                cos = mia._cos_sim(ref, got)
                log(rank, f"  [{tag} VERIFY-PARITY] K={kv} ({rp}): max_abs_diff={diff:.6f} cos={cos:.8f}")
                assert diff < 2e-3, f"{tag} parity failed for K={kv} ({rp}): max_abs_diff={diff}"
                del lin, ref, got, tr_d, suh_d, svh_d, mul1_d
            torch.cuda.empty_cache()
        dist.barrier()

        # 2) Cosine similarity vs untouched teacher head + representative dense weight
        def _load_pack(raw_pref):
            pack = {}
            for suf in ("trellis", "suh", "svh", "mul1"):
                sh = wm[f"{raw_pref}.{suf}"]
                with safe_open(os.path.join(model_dir, sh), framework="pt", device="cpu") as fh:
                    pack[suf] = fh.get_tensor(f"{raw_pref}.{suf}")
            return pack

        checks = []
        pv = t_head.shape[0]
        hp = _load_pack("head")
        w_hd = mia.reconstruct_exl3_to_out_in(hp["trellis"], hp["suh"], hp["svh"], hp["mul1"], dev,
                                              out_dtype=torch.float32, col_start=rank * pv, col_end=(rank + 1) * pv)
        checks.append((f"head[{rank*pv}:{(rank+1)*pv}]", mia._cos_sim(w_hd, t_head)))
        del hp, w_hd

        cdp = spec["check_dense_prefix"]
        dp = _load_pack(cdp)
        d_mod, _, d_mode, _ = _resolve_dense_module(net, cdp)
        if d_mode == "slice0":
            p0 = d_mod.weight.shape[0]
            w_d = mia.reconstruct_exl3_to_out_in(dp["trellis"], dp["suh"], dp["svh"], dp["mul1"], dev,
                                                 out_dtype=torch.float32, col_start=rank * p0, col_end=(rank + 1) * p0)
        else:
            w_d = mia.reconstruct_exl3_to_out_in(dp["trellis"], dp["suh"], dp["svh"], dp["mul1"], dev,
                                                 out_dtype=torch.float32)
        checks.append((cdp, mia._cos_sim(w_d, _teacher_weight_fp32(d_mod))))
        del dp, w_d

        # Optional non-EXL3 FP8 weight parity check (e.g. vcruz305 layers.0.attn.wq_a)
        nfp8 = spec.get("check_non_exl3_fp8")
        if nfp8 and f"{nfp8}.weight" in wm:
            w_sh = wm[f"{nfp8}.weight"]
            with safe_open(os.path.join(model_dir, w_sh), framework="pt", device="cpu") as fh:
                w_ext = fh.get_tensor(f"{nfp8}.weight").to(dev)
                sc_ext = fh.get_tensor(f"{nfp8}.scale").to(dev) if f"{nfp8}.scale" in wm else None
            if sc_ext is not None and w_ext.dtype == torch.float8_e4m3fn:
                w_ext_f = dsv41.unpack_dsv41_fp8_dense(w_ext, sc_ext).float()
            else:
                w_ext_f = w_ext.float()
            d_mod2, _, _, _ = _resolve_dense_module(net, nfp8)
            checks.append((f"non_exl3:{nfp8}", mia._cos_sim(w_ext_f, _teacher_weight_fp32(d_mod2))))
            del w_ext, sc_ext, w_ext_f

        min_cos = torch.tensor([min(c[1] for c in checks)], device=dev, dtype=torch.float64)
        dist.all_reduce(min_cos, op=dist.ReduceOp.MIN)
        if rank in (0, 1):
            for name, c in checks:
                print(f"  [{tag} VERIFY-TEACHER rank={rank}] {name}: cos={c:.6f}", flush=True)
        dist.barrier()
        log(rank, f"[{tag}] VERIFY PASSED (min_cos={min_cos.item():.6f})")
        assert min_cos.item() >= 0.98, f"{tag} teacher cos_sim failed: {min_cos.item()}"

    # ---- Free existing routed experts BEFORE loading new ones ----
    for L in range(40):
        for e in range(e_start, e_end):
            net.layers[L].ffn.experts[e] = None
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Single pass over each needed shard via safe_open ----
    pending = {}      # raw_pref -> dict of {suf: tensor}
    exp_pending = {}  # (L, e) -> dict of {proj: (tr, suh, svh, K)}
    consumed_prefs = set()
    n_experts_installed = 0

    for si, sh in enumerate(needed_shards, 1):
        with safe_open(os.path.join(model_dir, sh), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                dot = key.rfind(".")
                if dot == -1:
                    continue
                raw_pref, suf = key[:dot], key[dot + 1 :]
                if suf not in ("trellis", "suh", "svh", "mul1"):
                    continue
                info = needed_prefs.get(raw_pref)
                if info is None:
                    continue
                buf = pending.setdefault(raw_pref, {})
                buf[suf] = fh.get_tensor(key)
                if len(buf) == 4:
                    pending.pop(raw_pref)
                    consumed_prefs.add(raw_pref)
                    norm_pref, kind, meta = info
                    if kind == "dense":
                        mod, preserve_fp32, mode = meta
                        _install_dense(mod, buf, preserve_fp32, mode, rank, ws, dev, norm_pref)
                    else:
                        L, e, proj = meta
                        tr = buf["trellis"].to(dev).contiguous()
                        suh = buf["suh"].to(dev, dtype=torch.half).contiguous()
                        svh = buf["svh"].to(dev, dtype=torch.half).contiguous()
                        eb = exp_pending.setdefault((L, e), {})
                        eb[proj] = (tr, suh, svh, mia._trellis_k(tr))
                        if len(eb) == 3:
                            exp_pending.pop((L, e))
                            net.layers[L].ffn.experts[e] = mia._EXL3Expert(
                                eb["w1"], eb["w2"], eb["w3"],
                                scratch_w13, scratch_w2,
                                dsv41.DSV41_SWIGLU_LIMIT,
                            )
                            n_experts_installed += 1
                    del buf
        if rank == 0 and (si % 4 == 0 or si == len(needed_shards)):
            log(rank, f"  [{tag} load] {si}/{len(needed_shards)} shards ({time.perf_counter()-t0:.1f}s, exp={n_experts_installed}, VRAM={torch.cuda.memory_allocated(dev)/1e9:.1f}GB)")

    assert not pending, f"{tag} rank={rank} incomplete EXL3 prefixes: {len(pending)}"
    assert not exp_pending, f"{tag} rank={rank} incomplete routed experts: {len(exp_pending)}"
    assert consumed_prefs == set(needed_prefs.keys()), f"{tag} rank={rank} unconsumed: {len(needed_prefs) - len(consumed_prefs)}"
    assert n_experts_installed == 40 * n_local, f"{tag} rank={rank} experts={n_experts_installed} != {40 * n_local}"

    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    log(rank, f"[{tag}] LOAD COMPLETE in {time.perf_counter()-t0:.1f}s, VRAM={torch.cuda.memory_allocated(dev)/1e9:.1f}GB")


def run_eval_pass(net, t_hidden, t_head, s_head, data, tmask, batches, bpp, meta_path, spec, rank, ws, dev):
    tag = spec["tag"]
    rep_path = OUT / f"{tag}_kld4_report.json"
    if rep_path.exists():
        log(rank, f"[SKIP] {tag} already exists: {rep_path}")
        return 0.0
    per = {d: {k: [None] * data[d].shape[0] for k in ("kl", "top1", "top5", "ov", "tnll", "snll")} for d in k4.DOMS}
    t1 = time.perf_counter()
    npass = 0
    for d, r0, r1 in batches(bpp):
        hs = k4.forward_hidden(net, torch.tensor(data[d][r0:r1], device=dev))
        T = data[d].shape[1]
        for i in range(r1 - r0):
            ht = t_hidden[d][r0 + i].to(dev)
            tgt_all = torch.tensor(data[d][r0 + i, 1:], device=dev)
            acc = {k: [] for k in per[d]}
            for c0 in range(0, T - 1, HEAD_CHUNK):
                c1 = min(T - 1, c0 + HEAD_CHUNK)
                lt = k4.head_logits(ht[c0:c1], t_head, ws)
                ls = k4.head_logits(hs[i, c0:c1], s_head, ws)
                if rank == 0:
                    for k, v in k4.score_chunk(lt, ls, tgt_all[c0:c1]).items():
                        acc[k].append(v)
                del lt, ls
            if rank == 0:
                for k in acc:
                    per[d][k][r0 + i] = np.concatenate(acc[k])
            del ht
        del hs
        npass += 1
        elapsed = time.perf_counter() - t1

        if npass == 1:
            if rank == 0:
                p1_kl = float(per[d]["kl"][r0].mean())
                p1_t1 = 100.0 * float(per[d]["top1"][r0].mean())
                p1_tppl = math.exp(float(per[d]["tnll"][r0].mean()))
                p1_sppl = math.exp(float(per[d]["snll"][r0].mean()))
                log(rank, f"[PASS1-SANITY] {tag} {d}[{r0}:{r1}] KL={p1_kl:.5f} T1={p1_t1:.2f}% PPL={p1_tppl:.3f}->{p1_sppl:.3f} ({elapsed:.1f}s)")
                ok_p1 = 1 if (math.isfinite(p1_kl) and p1_kl < 1.5) else 0
            else:
                ok_p1 = 0
            ok_t = torch.tensor([ok_p1], device=dev, dtype=torch.int32)
            dist.broadcast(ok_t, 0)
            assert ok_t.item() == 1, f"Pass-1 sanity check failed for {tag}!"

        if rank == 0 and (npass <= 5 or npass % 10 == 0 or npass == 68):
            log(rank, f"  [{tag}] pass {npass}/68 {d}[{r0}:{r1}] ({elapsed:.1f}s, {elapsed/npass:.2f}s/pass)")

        if npass == 5 and (elapsed / npass) > MAX_PASS_S:
            log(rank, f"KLD4_MULTI_TOO_SLOW {tag} avg_s_per_pass={elapsed/npass:.2f} > {MAX_PASS_S}")
            dist.barrier()
            dist.destroy_process_group()
            sys.exit(12)

    eval_s = time.perf_counter() - t1
    if rank == 0:
        per_np = {d: {k: np.stack(v) for k, v in per[d].items()} for d in k4.DOMS}
        np.savez_compressed(
            OUT / f"{tag}_kld4_positions.npz",
            **{f"{d}.{k}": v for d in k4.DOMS for k, v in per_np[d].items()},
        )
        report = dict(
            model=spec["repo"],
            tag=tag,
            student_dir=spec["model_dir"],
            quant_format=spec["quant_format"],
            includes_lm4_engram=False,
            engram_mode="fp8_official",
            teacher="deepseek-ai/DeepSeek-V4.1-Flash-1214 (official FP8/FP4)",
            protocol="HTR standard 6-domain (Qwen4 K5bb / LFM3 scoring), fp64 from raw fp32 logits",
            eval_set=dict(path=k4.EVAL_NPZ, sha256=k4.EVAL_SHA, tokens=int(sum(v.size for v in data.values()))),
            overlap_mask=dict(path=k4.MASK_NPZ, rule="exclude position if its target token is inside an exact >=32-token span shared with calib_v4_8m_maca.npz (sha 40af8c98)"),
            top5_definition="teacher argmax in student top-5; top5_set_overlap_pct = kld3 legacy set-overlap",
            timing=dict(passes=npass, eval_s=round(eval_s, 1), avg_s_per_pass=round(eval_s / max(npass, 1), 2)),
            run_meta=json.loads(meta_path.read_text()),
            **k4.build_report(per_np, tmask),
        )
        rep_path.write_text(json.dumps(report, indent=2))
        s, o = report["standard"]["6DOM_OVERALL"], report["overlap_free"]["6DOM_OVERALL"]
        log(rank, f"[RESULT] {tag} 6DOM std KL={s['kl_mean']} T1={s['top1_pct']} T5={s['top5_pct']} "
                  f"PPL={s['ppl_teacher']}->{s['ppl_student']} | "
                  f"overlap-free KL={o['kl_mean']} T1={o['top1_pct']} T5={o['top5_pct']} ({o['tokens']} tok)")
    dist.barrier()
    log(rank, f"KLD4_MULTI_DONE {tag} eval_s={eval_s:.1f}")
    return eval_s


def main():
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    rank, ws = dist.get_rank(), dist.get_world_size()
    assert ws == 8, f"Expected TP=8, got {ws}"
    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    m_mod.world_size = ws
    m_mod.rank = rank
    m_mod.linear = mia._a100_linear_safe

    t_hid_path = OUT / "teacher_hidden.pt"
    meta_path = OUT / "run_meta.json"
    assert t_hid_path.exists(), f"Missing cached teacher_hidden.pt: {t_hid_path}"
    assert meta_path.exists(), f"Missing run_meta.json: {meta_path}"

    sha = hashlib.sha256(open(k4.EVAL_NPZ, "rb").read()).hexdigest()
    assert sha == k4.EVAL_SHA, f"eval npz sha mismatch {sha}"
    ev = np.load(k4.EVAL_NPZ)
    mk = np.load(k4.MASK_NPZ)
    data = {d: ev[d].astype(np.int64) for d in k4.DOMS}
    cov = {d: mk[d].astype(bool) for d in k4.DOMS}
    tmask = {d: cov[d][:, 1:] for d in k4.DOMS}

    meta = json.loads(meta_path.read_text())
    bpp = int(meta["rows_per_pass_cap"])
    log(rank, f"[INIT] Loading cached teacher_hidden.pt (bpp={bpp})")
    t_hidden = torch.load(t_hid_path, map_location="cpu")

    def batches(b_cap):
        for d in k4.DOMS:
            rows, T = data[d].shape
            B = max(1, min(b_cap, k4.TOKENS_PER_PASS // T))
            for r0 in range(0, rows, B):
                yield d, r0, min(rows, r0 + B)

    cfg = json.load(open(os.path.join(k3.HF_DIR, "inference", "config.json")))
    margs = ModelArgs(**{k: v for k, v in cfg.items() if k in ModelArgs.__dataclass_fields__})
    margs.max_batch_size = max(1, k4.TOKENS_PER_PASS // 2048)
    margs.max_seq_len = 8192 + 64
    margs.vision_n_layers = 0
    margs.dspark_block_size = 0
    margs.o_group_dim = margs.n_heads * margs.head_dim // margs.o_groups

    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device(dev)
    from transformers import AutoTokenizer
    net = Transformer(margs, tokenizer=AutoTokenizer.from_pretrained(k3.HF_DIR, trust_remote_code=True))
    net.eval()
    t0 = time.perf_counter()
    log(rank, "[TEACHER] fast-loading non-routed official FP8 DeepSeek-V4.1-Flash-1214 TP=8 ...")
    mia.load_hf_non_routed_into_tp_model(net, k3.HF_DIR, rank, ws, dev)
    dist.barrier()
    log(rank, f"[TEACHER] loaded in {time.perf_counter()-t0:.0f}s VRAM={torch.cuda.memory_allocated(dev)/1e9:.1f}GB")

    t_head = net.head.weight.detach().clone()
    scratch_w13 = torch.empty((dsv41.DSV41_HIDDEN, dsv41.DSV41_MOE_INTER), dtype=torch.half, device=dev)
    scratch_w2 = torch.empty((dsv41.DSV41_MOE_INTER, dsv41.DSV41_HIDDEN), dtype=torch.half, device=dev)

    for idx_m, spec in enumerate(MODELS):
        if idx_m > 0:
            rem = (DEADLINE_EPOCH - time.time()) if DEADLINE_EPOCH > 0 else 1e9
            rem_t = torch.tensor([rem], device=dev, dtype=torch.float64)
            dist.broadcast(rem_t, 0)
            if rem_t.item() < SKIP_SECOND_MIN_REM_S:
                log(rank, f"KLD4_MULTI_SKIP_{spec['tag']} remaining_s={rem_t.item():.0f} < {SKIP_SECOND_MIN_REM_S}")
                continue
        verify_and_replace_indexed_exl3(
            net, spec, rank, ws, dev, t_head=t_head, verify_teacher_dense=True,
            scratch_w13=scratch_w13, scratch_w2=scratch_w2,
        )
        s_head = net.head.weight.detach()
        run_eval_pass(net, t_hidden, t_head, s_head, data, tmask, batches, bpp, meta_path, spec, rank, ws, dev)

    dist.barrier()
    log(rank, "KLD4_MULTI_ALL_DONE")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
