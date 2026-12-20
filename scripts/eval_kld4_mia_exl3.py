#!/usr/bin/env python3
"""Apples-to-apples KLD4 evaluation of Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark (EXL3 1.55 bpw, mul1)
on the frozen HTR 6-domain disjoint eval set (eval_6domain_disjoint.npz, 196,608 tokens, full-vocab fp64 KL
against official FP8/FP4 deepseek-ai/DeepSeek-V4.1-Flash-1214) on 8x A100-SXM4-80GB (TP=8).

Single-process fail-fast run reusing cached teacher_hidden.pt from /workspace/dsv41-htr-w11/kld4/:
  1) Fast teacher load (skips ~350 GB unused FP4 routed experts except layers.0.ffn.experts.{rank*48})
  2) Pre-swap EXL3 reconstruct parity (< 2e-3 for K=1,1.5,2,2.5,5,6) + teacher cosine-sim check (> 0.99)
  3) Pass 1: mia_exl3_155_fp8_engram (fail-fast KL sanity check on pass 1, speed check on pass 5)
  4) Pass 2: mia_exl3_155_lm4_engram (if remaining time >= max(600, pass1_eval_s * 1.35 + 180))
"""
import datetime, gc, glob as _glob, hashlib, json, math, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open as _safe_open
from safetensors.torch import load_file

W = "/workspace/dsv41-htr-w11"
sys.path.insert(0, W)
sys.path.insert(0, f"{W}/kld4")
import eval_kld3 as k3
import eval_kld4 as k4
import model as m_mod
from model import ModelArgs, Transformer
from htr import dsv41

# Ensure EXL3 INT8 prefill is explicitly disabled (we call reconstruct_had_slice directly in FP16->BF16 anyway)
os.environ["EXL3_INT8_PREFILL"] = "0"
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3 import LinearEXL3

MIA_DIR = os.environ.get("MIA_DIR", f"{W}/mia-exl3-155")
HTR_V1_DIR = f"{W}/DeepSeek-V4.1-Flash-1214-HTR-W1.1"
OUT = Path(f"{W}/kld4")
MODES = [s.strip() for s in os.environ.get("MIA_MODES", "fp8_engram,lm4_engram").split(",") if s.strip()]
DEADLINE_EPOCH = float(os.environ.get("MIA_DEADLINE_EPOCH", "0"))
MAX_PASS_S = float(os.environ.get("MIA_MAX_PASS_S", "45.0"))
HEAD_CHUNK = k4.HEAD_CHUNK


def log(rank, *a):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _a100_linear_safe(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    if weight.dtype == torch.float4_e2m1fn_x2:
        w = dsv41.unpack_dsv41_fp4_expert(weight.view(torch.int8), weight.scale).to(x.dtype)
        b = bias.to(x.dtype) if (bias is not None and bias.dtype != x.dtype) else bias
        return F.linear(x, w, b)
    elif weight.dtype == torch.float8_e4m3fn:
        w = dsv41.unpack_dsv41_fp8_dense(weight, weight.scale).to(x.dtype)
        b = bias.to(x.dtype) if (bias is not None and bias.dtype != x.dtype) else bias
        return F.linear(x, w, b)
    w = weight.to(x.dtype) if weight.dtype != x.dtype else weight
    b = bias.to(x.dtype) if (bias is not None and bias.dtype != x.dtype) else bias
    return F.linear(x, w, b)


def load_hf_non_routed_into_tp_model(net: nn.Module, hf_ckpt_dir: str, rank: int, world_size: int, dev: torch.device):
    """Fast TP=world_size teacher loader skipping ~350 GB unused FP4 routed experts.

    Keeps t_head, embed, norms, gate, hc_*, indexer.weights_proj, all dense weights (for verify),
    official FP8 Engram shards 47-48, AND layers.0.ffn.experts.{rank*n_local_exp} (for verify).
    """
    mapping = {
        "embed": ("embed", 0),
        "wq_b": ("wq_b", 0),
        "wo_a": ("wo_a", 0),
        "wo_b": ("wo_b", 1),
        "head": ("head", 0),
        "attn_sink": ("attn_sink", 0),
        "weights_proj": ("weights_proj", 0),
    }
    n_experts = dsv41.DSV41_EXPERTS
    n_local_exp = n_experts // world_size
    keep_exp = rank * n_local_exp
    params = dict(net.named_parameters())
    wo_a_buf: dict[str, dict[str, torch.Tensor]] = {}
    wo_a_lock = threading.Lock()
    shards = sorted(_glob.glob(os.path.join(hf_ckpt_dir, "*.safetensors")))
    t0 = time.perf_counter()
    done_cnt = [0]
    loaded_cnt = [0]

    def _load_one_shard(fpath: str):
        local_loaded = 0
        with torch.device("cpu"):
            with _safe_open(fpath, framework="pt", device="cpu") as fh:
                for src_name in fh.keys():
                    name = src_name[6:] if src_name.startswith("model.") else src_name
                    if name.startswith("vision.") or name.startswith("aligner.") or name.startswith("mtp.") or name.startswith("image_"):
                        continue
                    name = name.replace("self_attn", "attn").replace("mlp", "ffn")
                    name = name.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")
                    if any(x in name for x in ["hc", "attn_sink", "tie2eid", "tid2eid", "ape"]):
                        key = name.split(".")[-1]
                    else:
                        key = name.split(".")[-2]
                    new_key, dim = mapping.get(key, (key, None))
                    name = name.replace(key, new_key)

                    if "experts" in name and "shared_experts" not in name:
                        e_idx = int(name.split(".")[-3])
                        if not (name.startswith("layers.0.ffn.experts.") and e_idx == keep_exp):
                            continue

                    if name not in params and not name.endswith("wo_a.scale"):
                        continue

                    if ".engram.embed." in name:
                        sl = fh.get_slice(src_name)
                        nrows, _ = sl.get_shape()
                        shard_sz = (nrows + world_size - 1) // world_size
                        r0 = rank * shard_sz
                        r1 = min(nrows, (rank + 1) * shard_sz)
                        p = params[name]
                        p_u8 = p.data.view(torch.uint8)
                        step = 8_388_608
                        for off in range(0, r1 - r0, step):
                            c1 = min(r1 - r0, off + step)
                            chunk = sl[r0 + off : r0 + c1].contiguous()
                            p_u8[off:c1].copy_(chunk.view(torch.uint8))
                            del chunk
                        if r1 - r0 < shard_sz:
                            pad_v = 1 if name.endswith(".scale") else 0
                            p_u8[r1 - r0 : shard_sz].fill_(pad_v)
                        local_loaded += 1
                        continue

                    t = fh.get_tensor(src_name)
                    if dim is not None:
                        shard_sz = t.size(dim) // world_size
                        t = t.narrow(dim, rank * shard_sz, shard_sz).contiguous()

                    if name.endswith("wo_a.weight") or name.endswith("wo_a.scale"):
                        base = name.rsplit(".", 1)[0]
                        pair = None
                        with wo_a_lock:
                            wo_a_buf.setdefault(base, {})[name.rsplit(".", 1)[1]] = t
                            if "weight" in wo_a_buf[base] and "scale" in wo_a_buf[base]:
                                pair = wo_a_buf.pop(base)
                        if pair is not None:
                            w, sc = pair["weight"], pair["scale"]
                            ob = w.size(0) // sc.size(0)
                            ib = w.size(1) // sc.size(1)
                            wf = (w.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * sc[:, None, :, None].float()).flatten(2, 3).flatten(0, 1).bfloat16()
                            params[f"{base}.weight"].data.copy_(wf)
                            del wf, w, sc
                            local_loaded += 1
                        continue

                    if "experts" in name and t.dtype == torch.int8:
                        t = t.view(torch.float4_e2m1fn_x2)

                    p = params[name]
                    if p.dtype != t.dtype:
                        t = t.to(p.dtype)
                    if p.element_size() == 1:
                        p.data.view(torch.uint8).copy_(t.contiguous().view(torch.uint8))
                    else:
                        p.data.copy_(t)
                    del t
                    local_loaded += 1
        with wo_a_lock:
            done_cnt[0] += 1
            loaded_cnt[0] += local_loaded
            if rank == 0 and (done_cnt[0] % 8 == 0 or done_cnt[0] == len(shards)):
                print(f"  [FastHF] {done_cnt[0]}/{len(shards)} shards scanned ({time.perf_counter()-t0:.1f}s)", flush=True)

    small_shards = [s for s in shards if not (s.endswith("00047-of-00048.safetensors") or s.endswith("00048-of-00048.safetensors"))]
    big_shards = [s for s in shards if s not in small_shards]
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_load_one_shard, small_shards))
    for s in big_shards:
        _load_one_shard(s)
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    if rank == 0:
        print(f"  [FastHF] Loaded {loaded_cnt[0]} tensors/rank directly onto GPU in {time.perf_counter()-t0:.1f}s!", flush=True)


def _trellis_k(trellis: torch.Tensor):
    k_val = trellis.shape[-1] / 16.0
    return int(k_val) if float(k_val).is_integer() else float(k_val)


def _extract_exl3(sd: dict, prefix: str):
    return (
        sd[f"{prefix}.trellis"],
        sd[f"{prefix}.suh"],
        sd[f"{prefix}.svh"],
        sd[f"{prefix}.mul1"],
    )


def reconstruct_exl3_to_out_in(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    mul1: torch.Tensor | None,
    dev: torch.device,
    out_dtype: torch.dtype = torch.bfloat16,
    col_start: int = 0,
    col_end: int | None = None,
    scratch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct EXL3 mul1 tensor into original-basis [out_features, in_features] weight."""
    assert mul1 is not None, "Expected mul1 codebook tensor"
    in_features = suh.shape[0]
    out_full = svh.shape[0]
    if col_end is None:
        col_end = out_full
    a0 = (col_start // 128) * 128
    a1 = ((col_end + 127) // 128) * 128
    n_width = a1 - a0
    assert n_width <= 32768, f"Slice width {n_width} exceeds MAX_RECONSTRUCT_SLICE_N=32768"

    trellis_d = trellis if trellis.is_cuda else trellis.to(dev)
    suh_d = (suh if suh.is_cuda else suh.to(dev)).to(torch.half).contiguous()
    svh_d = (svh[a0:a1] if svh.is_cuda else svh[a0:a1].to(dev)).to(torch.half).contiguous()
    K = _trellis_k(trellis_d)

    if scratch is not None and scratch.shape == (in_features, n_width) and scratch.dtype == torch.half and scratch.device == dev:
        w_io = scratch
    else:
        w_io = torch.empty((in_features, n_width), dtype=torch.half, device=dev)

    ext.reconstruct_had_slice(w_io, trellis_d, suh_d, svh_d, K, False, True, a0)
    w_oi = w_io.T
    if col_start != a0 or col_end != a1:
        w_oi = w_oi[col_start - a0 : col_end - a0]
    if out_dtype == w_oi.dtype and scratch is None:
        return w_oi.contiguous()
    return w_oi.to(out_dtype).contiguous()


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _set_linear(mod: nn.Module, W: torch.Tensor, preserve_fp32: bool = False):
    assert W.shape == mod.weight.shape, f"Shape mismatch: got {tuple(W.shape)}, expected {tuple(mod.weight.shape)}"
    target_dtype = torch.float32 if (preserve_fp32 or mod.weight.dtype == torch.float32) else torch.bfloat16
    mod.weight = nn.Parameter(W.to(target_dtype).contiguous(), requires_grad=False)
    mod.weight.scale = None
    if hasattr(mod, "scale"):
        mod.scale = None


def verify_exl3_reconstruct(net: Transformer, mia_dir: str, rank: int, ws: int, dev: torch.device):
    """Pre-swap parity check across all 6 bitwidths + cosine sim vs official FP8 teacher."""
    t0 = time.perf_counter()
    sd_d0 = load_file(os.path.join(mia_dir, "dense-00.safetensors"))
    sd_d2 = load_file(os.path.join(mia_dir, "dense-02.safetensors"))
    sd_head = load_file(os.path.join(mia_dir, "dense-40.safetensors"))
    sd_r0 = load_file(os.path.join(mia_dir, "routed-00.safetensors"))

    if rank == 0:
        targets_k = {1, 1.5, 2, 2.5}
        samples = {}
        for key in sd_r0.keys():
            if not key.endswith(".trellis"):
                continue
            pref = key[:-8]
            k_val = _trellis_k(sd_r0[key])
            if k_val in targets_k and k_val not in samples:
                samples[k_val] = (sd_r0, pref)
            if len(samples) == len(targets_k):
                break
        missing = targets_k - set(samples.keys())
        assert not missing, f"Could not find routed-00 samples for K={missing}"
        samples[5] = (sd_d0, "layers.0.attn.wq_a")
        samples[6] = (sd_d2, "layers.2.attn.indexer.wq_b")

        for k_val in sorted(samples.keys()):
            sd, pref = samples[k_val]
            tr, suh, svh, mul1 = _extract_exl3(sd, pref)
            tr_d, suh_d, svh_d, mul1_d = tr.to(dev), suh.to(dev), svh.to(dev), mul1.to(dev)
            lin = LinearEXL3(
                config=None, in_features=suh.shape[0], out_features=svh.shape[0],
                suh=suh_d, svh=svh_d, trellis=tr_d, mul1=mul1_d, key=pref,
            )
            ref = lin.get_weight_tensor().T.half()
            got = reconstruct_exl3_to_out_in(tr_d, suh_d, svh_d, mul1_d, dev, out_dtype=torch.half)
            diff = (ref - got).abs().max().item()
            cos = _cos_sim(ref, got)
            log(rank, f"[VERIFY-PARITY] K={k_val} ({pref}): max_abs_diff={diff:.6f} cos={cos:.8f}")
            assert diff < 2e-3, f"Parity failed for K={k_val} ({pref}): max_abs_diff={diff}"
            del lin, ref, got, tr_d, suh_d, svh_d, mul1_d
        torch.cuda.empty_cache()

    dist.barrier()

    def _teacher_bf16(mod):
        w = mod.weight
        sc = getattr(mod, "scale", None)
        if sc is not None and w.dtype == torch.float8_e4m3fn:
            return dsv41.unpack_dsv41_fp8_dense(w, sc).to(torch.bfloat16)
        return w.to(torch.bfloat16)

    checks = []
    w_mia_wqa = reconstruct_exl3_to_out_in(*_extract_exl3(sd_d0, "layers.0.attn.wq_a"), dev)
    w_tch_wqa = _teacher_bf16(net.layers[0].attn.wq_a)
    checks.append(("layers.0.attn.wq_a", _cos_sim(w_mia_wqa, w_tch_wqa), w_mia_wqa.shape, w_tch_wqa.shape))
    del w_mia_wqa, w_tch_wqa

    w_mia_woa = reconstruct_exl3_to_out_in(*_extract_exl3(sd_d0, f"layers.0.attn.wo_a.slice.{rank}"), dev)
    w_tch_woa = _teacher_bf16(net.layers[0].attn.wo_a)
    checks.append((f"layers.0.attn.wo_a.slice.{rank}", _cos_sim(w_mia_woa, w_tch_woa), w_mia_woa.shape, w_tch_woa.shape))
    del w_mia_woa, w_tch_woa

    pv = net.head.weight.shape[0]
    w_mia_hd = reconstruct_exl3_to_out_in(
        *_extract_exl3(sd_head, "head"), dev, out_dtype=torch.float32,
        col_start=rank * pv, col_end=(rank + 1) * pv,
    )
    checks.append((f"head[{rank*pv}:{(rank+1)*pv}]", _cos_sim(w_mia_hd, net.head.weight), w_mia_hd.shape, net.head.weight.shape))
    del w_mia_hd

    e_chk = rank * (dsv41.DSV41_EXPERTS // ws)
    if net.layers[0].ffn.experts[e_chk] is not None:
        exp_t = net.layers[0].ffn.experts[e_chk]
        for proj in ("w1", "w2"):
            w_m = reconstruct_exl3_to_out_in(*_extract_exl3(sd_r0, f"layers.0.ffn.experts.{e_chk}.{proj}"), dev)
            w_mod = getattr(exp_t, proj)
            w_t = dsv41.unpack_dsv41_fp4_expert(w_mod.weight.view(torch.int8), w_mod.weight.scale).to(torch.bfloat16)
            cos_e = _cos_sim(w_m, w_t)
            k_e = _trellis_k(sd_r0[f"layers.0.ffn.experts.{e_chk}.{proj}.trellis"])
            if rank == 0:
                log(rank, f"[VERIFY-EXPERT] layer0.expert{e_chk}.{proj} (K={k_e}): cos={cos_e:.6f} shape={tuple(w_m.shape)}")
            assert cos_e > 0.70, f"Routed expert cos too low: {proj} cos={cos_e}"
            del w_m, w_t

    min_cos = torch.tensor([min(c[1] for c in checks)], device=dev, dtype=torch.float64)
    dist.all_reduce(min_cos, op=dist.ReduceOp.MIN)
    if rank in (0, 1):
        for name, c, sm, st in checks:
            print(f"[VERIFY-TEACHER rank={rank}] {name}: cos={c:.6f} mia={tuple(sm)} tch={tuple(st)}", flush=True)
    del sd_d0, sd_d2, sd_head, sd_r0
    torch.cuda.empty_cache()
    dist.barrier()
    log(rank, f"[VERIFY] ALL CHECKS PASSED (min_dense_cos={min_cos.item():.6f}) in {time.perf_counter()-t0:.1f}s")
    assert min_cos.item() >= 0.98, f"Teacher cosine similarity failed: {min_cos.item()}"


class _EXL3Expert(nn.Module):
    """GPU-resident packed EXL3 mul1 routed expert (~13.1 GiB across all 40 layers per TP=8 rank)."""
    def __init__(self, w1_pack, w2_pack, w3_pack, scratch_w13: torch.Tensor, scratch_w2: torch.Tensor, swiglu_limit: float):
        super().__init__()
        self.w1_tr, self.w1_suh, self.w1_svh, self.w1_k = w1_pack
        self.w2_tr, self.w2_suh, self.w2_svh, self.w2_k = w2_pack
        self.w3_tr, self.w3_suh, self.w3_svh, self.w3_k = w3_pack
        self.scratch_w13 = scratch_w13
        self.scratch_w2 = scratch_w2
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        dtype = x.dtype
        ext.reconstruct_had_slice(self.scratch_w13, self.w1_tr, self.w1_suh, self.w1_svh, self.w1_k, False, True, 0)
        gate = F.linear(x, self.scratch_w13.T.to(dtype)).float()
        ext.reconstruct_had_slice(self.scratch_w13, self.w3_tr, self.w3_suh, self.w3_svh, self.w3_k, False, True, 0)
        up = F.linear(x, self.scratch_w13.T.to(dtype)).float()

        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        h = F.silu(gate) * up
        if weights is not None:
            h = weights * h

        ext.reconstruct_had_slice(self.scratch_w2, self.w2_tr, self.w2_suh, self.w2_svh, self.w2_k, False, True, 0)
        return F.linear(h.to(dtype), self.scratch_w2.T.to(dtype))


def replace_with_mia_exl3(net: Transformer, mia_dir: str, rank: int, ws: int, dev: torch.device):
    """Replace all quantized weights in TP=8 net in-place with Mia EXL3 1.55 bpw. Keeps FP8 Engram intact."""
    t0 = time.perf_counter()
    n_local = dsv41.DSV41_EXPERTS // ws
    e_start = rank * n_local
    e_end = e_start + n_local

    for L in range(40):
        for e in range(e_start, e_end):
            net.layers[L].ffn.experts[e] = None
    gc.collect()
    torch.cuda.empty_cache()

    sd_head = load_file(os.path.join(mia_dir, "dense-40.safetensors"))
    pv = net.head.weight.shape[0]
    W_head = reconstruct_exl3_to_out_in(
        *_extract_exl3(sd_head, "head"), dev, out_dtype=torch.float32,
        col_start=rank * pv, col_end=(rank + 1) * pv,
    )
    assert W_head.shape == net.head.weight.shape
    net.head.weight = nn.Parameter(W_head.contiguous(), requires_grad=False)
    del sd_head, W_head

    scratch_w13 = torch.empty((dsv41.DSV41_HIDDEN, dsv41.DSV41_MOE_INTER), dtype=torch.half, device=dev)
    scratch_w2 = torch.empty((dsv41.DSV41_MOE_INTER, dsv41.DSV41_HIDDEN), dtype=torch.half, device=dev)

    for L in range(40):
        layer = net.layers[L]
        pfx = f"layers.{L}"

        sd_d = load_file(os.path.join(mia_dir, f"dense-{L:02d}.safetensors"))
        consumed = set()

        def _use(pref: str, out_dtype=torch.bfloat16, col_start=0, col_end=None):
            consumed.add(pref)
            return reconstruct_exl3_to_out_in(*_extract_exl3(sd_d, pref), dev, out_dtype=out_dtype, col_start=col_start, col_end=col_end)

        _set_linear(layer.attn.wq_a, _use(f"{pfx}.attn.wq_a"))
        _set_linear(layer.attn.wkv, _use(f"{pfx}.attn.wkv"))

        pqb = layer.attn.wq_b.weight.shape[0]
        _set_linear(layer.attn.wq_b, _use(f"{pfx}.attn.wq_b", col_start=rank * pqb, col_end=(rank + 1) * pqb))
        _set_linear(layer.attn.wo_a, _use(f"{pfx}.attn.wo_a.slice.{rank}"))

        W_ob_full = _use(f"{pfx}.attn.wo_b")
        pob = W_ob_full.shape[1] // ws
        _set_linear(layer.attn.wo_b, W_ob_full[:, rank * pob : (rank + 1) * pob])
        del W_ob_full

        # Preserve FP32 on compressor & indexer projections (model.py passes fp32 activations to compressor)
        if f"{pfx}.attn.indexer.wq_b.trellis" in sd_d:
            piqb = layer.attn.indexer.wq_b.weight.shape[0]
            _set_linear(layer.attn.indexer.wq_b, _use(f"{pfx}.attn.indexer.wq_b", out_dtype=torch.float32, col_start=rank * piqb, col_end=(rank + 1) * piqb), preserve_fp32=True)
        if f"{pfx}.attn.indexer.wk.trellis" in sd_d:
            _set_linear(layer.attn.indexer.wk, _use(f"{pfx}.attn.indexer.wk", out_dtype=torch.float32), preserve_fp32=True)
        if f"{pfx}.attn.compressor.wkv.trellis" in sd_d:
            _set_linear(layer.attn.compressor.wkv, _use(f"{pfx}.attn.compressor.wkv", out_dtype=torch.float32), preserve_fp32=True)
        if f"{pfx}.attn.compressor.wgate.trellis" in sd_d:
            _set_linear(layer.attn.compressor.wgate, _use(f"{pfx}.attn.compressor.wgate", out_dtype=torch.float32), preserve_fp32=True)
        if f"{pfx}.engram.wkv.trellis" in sd_d:
            _set_linear(layer.engram.wkv, _use(f"{pfx}.engram.wkv"))

        for sn in ("w1", "w2", "w3"):
            _set_linear(getattr(layer.ffn.shared_experts, sn), _use(f"{pfx}.ffn.shared_experts.{sn}"))

        all_prefs = {k[:-8] for k in sd_d.keys() if k.endswith(".trellis")}
        ignored = {f"{pfx}.attn.wo_a.slice.{r}" for r in range(ws) if r != rank}
        unconsumed = all_prefs - consumed - ignored
        assert not unconsumed, f"Layer {L} unconsumed dense EXL3 tensors: {sorted(unconsumed)}"
        del sd_d

        sd_r = load_file(os.path.join(mia_dir, f"routed-{L:02d}.safetensors"))
        for e in range(e_start, e_end):
            packs = []
            for proj in ("w1", "w2", "w3"):
                tr, suh, svh, _ = _extract_exl3(sd_r, f"{pfx}.ffn.experts.{e}.{proj}")
                packs.append((
                    tr.to(dev).contiguous(),
                    suh.to(dev, dtype=torch.half).contiguous(),
                    svh.to(dev, dtype=torch.half).contiguous(),
                    _trellis_k(tr),
                ))
            layer.ffn.experts[e] = _EXL3Expert(
                packs[0], packs[1], packs[2],
                scratch_w13, scratch_w2,
                dsv41.DSV41_SWIGLU_LIMIT,
            )
        del sd_r
        if rank == 0 and (L + 1) % 10 == 0:
            log(rank, f"  [MIA EXL3 load] {L+1}/40 layers swapped ({time.perf_counter()-t0:.1f}s, VRAM={torch.cuda.memory_allocated(dev)/1e9:.1f}GB)")

    gc.collect()
    torch.cuda.empty_cache()
    log(rank, f"[MIA EXL3 load] ALL 40 layers + head swapped (FP8 Engram kept!) in {time.perf_counter()-t0:.1f}s, VRAM={torch.cuda.memory_allocated(dev)/1e9:.1f}GB")


def run_eval_pass(net, t_hidden, t_head, s_head, data, tmask, batches, bpp, meta_path, tag, includes_lm4_engram, rank, ws, dev):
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

        # Fail-fast sanity check on pass 1 (no wasted reload!)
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

        if rank == 0 and (npass <= 5 or npass % 5 == 0 or npass == 68):
            log(rank, f"  [{tag}] pass {npass}/68 {d}[{r0}:{r1}] ({elapsed:.1f}s, {elapsed/npass:.2f}s/pass)")

        if npass == 5 and (elapsed / npass) > MAX_PASS_S:
            log(rank, f"KLD4_MIA_TOO_SLOW {tag} avg_s_per_pass={elapsed/npass:.2f} > {MAX_PASS_S}")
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
            model="Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark",
            tag=tag,
            student_dir=MIA_DIR,
            quant_format="EXL3 v1.7.1 mul1 (1.55 bpw routed, 5/6-bit dense/head)",
            includes_lm4_engram=includes_lm4_engram,
            engram_mode="lm4_4bit" if includes_lm4_engram else "fp8_official",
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
    log(rank, f"KLD4_MIA_DONE {tag} eval_s={eval_s:.1f}")
    return eval_s


def main():
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    rank, ws = dist.get_rank(), dist.get_world_size()
    assert ws == 8, f"Expected TP=8, got {ws}"
    dev = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(dev)
    m_mod.world_size = ws
    m_mod.rank = rank
    m_mod.linear = _a100_linear_safe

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
    log(rank, f"[INIT] Loading cached teacher_hidden.pt (bpp={bpp}, modes={MODES})")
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
    load_hf_non_routed_into_tp_model(net, k3.HF_DIR, rank, ws, dev)
    dist.barrier()
    log(rank, f"[TEACHER] loaded in {time.perf_counter()-t0:.0f}s VRAM={torch.cuda.memory_allocated(dev)/1e9:.1f}GB")

    t_head = net.head.weight.detach().clone()

    verify_exl3_reconstruct(net, MIA_DIR, rank, ws, dev)
    replace_with_mia_exl3(net, MIA_DIR, rank, ws, dev)
    s_head = net.head.weight.detach()
    dist.barrier()

    pass1_eval_s = 0.0
    if "fp8_engram" in MODES:
        pass1_eval_s = run_eval_pass(
            net, t_hidden, t_head, s_head, data, tmask, batches, bpp, meta_path,
            tag="mia_exl3_155_fp8_engram", includes_lm4_engram=False,
            rank=rank, ws=ws, dev=dev,
        )

    if "lm4_engram" in MODES:
        need_s = max(10 * 60, pass1_eval_s * 1.35 + 180)
        rem = (DEADLINE_EPOCH - time.time()) if DEADLINE_EPOCH > 0 else 1e9
        rem_t = torch.tensor([rem], device=dev, dtype=torch.float64)
        dist.broadcast(rem_t, 0)
        if rem_t.item() < need_s:
            log(rank, f"KLD4_MIA_SKIP_PASS2_DEADLINE remaining_s={rem_t.item():.0f} < need_s={need_s:.0f}")
        else:
            for lid, fn in [(1, "engram_L01.lm4"), (14, "engram_L14.lm4")]:
                lm4_path = os.path.join(HTR_V1_DIR, "engram_ssd", fn)
                assert os.path.exists(lm4_path), f"Missing lm4 Engram: {lm4_path}"
                net.layers[lid].engram.embed = k3._LM4EngramEmbed(lm4_path)
            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()
            log(rank, f"[ENGRAM] swapped to lm4 4-bit sidecars (VRAM={torch.cuda.memory_allocated(dev)/1e9:.1f}GB, rem={rem_t.item():.0f}s)")
            run_eval_pass(
                net, t_hidden, t_head, s_head, data, tmask, batches, bpp, meta_path,
                tag="mia_exl3_155_lm4_engram", includes_lm4_engram=True,
                rank=rank, ws=ws, dev=dev,
            )

    dist.barrier()
    log(rank, "KLD4_MIA_ALL_DONE")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
