#!/usr/bin/env python
"""Minimal GGUF metadata/tensor anatomy reader (no dependencies).
Usage: python gguf_info.py model.gguf [--json out.json]
Prints architecture, layers, experts, context length, tensor byte totals by group,
and estimated expert / non-expert / per-token bytes.
"""
import json
import struct
import sys

GGUF_TYPES = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4), 5: ("i", 4),
              6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8), 12: ("d", 8)}
# ggml type -> (block size, bytes per block)
GGML_TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 34), 3: (32, 36), 6: (32, 22), 7: (32, 24),
              8: (32, 34), 9: (32, 36), 10: (256, 84), 11: (256, 110), 12: (256, 144),
              13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
              18: (256, 98), 19: (256, 110), 20: (256, 50), 21: (256, 110), 22: (256, 82),
              23: (256, 136), 24: (1, 1), 25: (32, 18), 26: (32, 20), 27: (32, 24),
              28: (32, 24), 29: (256, 56), 30: (256, 68), 34: (256, 54), 35: (256, 66),
              36: (256, 74), 37: (256, 86), 38: (256, 56), 39: (256, 68)}


class Reader:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.f.read(8))[0]

    def i64(self):
        return struct.unpack("<q", self.f.read(8))[0]

    def string(self):
        n = self.u64()
        return self.f.read(n).decode("utf-8", "ignore")

    def value(self, t):
        if t in GGUF_TYPES:
            fmt, sz = GGUF_TYPES[t]
            return struct.unpack("<" + fmt, self.f.read(sz))[0]
        if t == 8:
            return self.string()
        if t == 9:
            et = self.u32(); n = self.u64()
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"unknown gguf type {t}")


def main():
    path = sys.argv[1]
    outjson = sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--json" else None
    with open(path, "rb") as f:
        r = Reader(f)
        magic = f.read(4)
        assert magic == b"GGUF", magic
        ver = r.u32(); n_tensors = r.u64(); n_kv = r.u64()
        meta = {}
        for _ in range(n_kv):
            k = r.string(); t = r.u32()
            v = r.value(t)
            if isinstance(v, list) and len(v) > 32:
                v = f"<list len={len(v)}>"
            meta[k] = v
        tensors = []
        groups = {}
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            tt = r.u32(); off = r.u64()
            bs, bb = GGML_TYPES.get(tt, (1, 4))
            n_elem = 1
            for d in dims:
                n_elem *= d
            nbytes = (n_elem // bs if bs > 0 else n_elem) * bb
            # Handle non-divisible edge conservatively
            if bs > 0 and n_elem % bs:
                nbytes = (n_elem // bs + 1) * bb
            if "exps" in name or "expert" in name:
                g = "experts"
            elif "per_layer_token_embd" in name or "engram" in name:
                g = "engram"
            elif "token_embd" in name or "output" in name or "lm_head" in name:
                g = "embed_head"
            elif "attn" in name or "attention" in name:
                g = "attention"
            elif "ssm" in name or "delta" in name or "linear_attn" in name or "conv" in name:
                g = "linear_or_ssm"
            elif "ffn" in name or "mlp" in name:
                g = "ffn_nonexpert"
            else:
                g = "other"
            groups[g] = groups.get(g, 0) + nbytes
            tensors.append({"name": name, "dims": dims, "type": tt, "bytes": nbytes, "group": g})
        file_size = __import__("os").path.getsize(path)

    arch = meta.get("general.architecture", "?")
    L = meta.get(f"{arch}.block_count")
    E = meta.get(f"{arch}.expert_count")
    K = meta.get(f"{arch}.expert_used_count")
    ctx = meta.get(f"{arch}.context_length")
    params = sum(t["bytes"] for t in tensors)
    summary = {
        "file": path, "file_bytes": file_size, "gguf_version": ver, "arch": arch,
        "name": meta.get("general.name"), "block_count": L, "expert_count": E,
        "expert_used_count": K, "context_length": ctx,
        "expert_bytes": groups.get("experts", 0),
        "engram_bytes": groups.get("engram", 0),
        "groups_bytes": groups,
        "tensor_count": n_tensors,
        "tensor_bytes_sum": params,
        "meta_keys": {k: meta[k] for k in meta if not isinstance(meta[k], (list, dict))}
    }
    if E and K:
        summary["expert_bytes_per_token"] = int(groups.get("experts", 0) * K / E)
    print(json.dumps(summary, indent=2))
    if outjson:
        with open(outjson, "w") as f:
            json.dump({"summary": summary, "tensors": tensors}, f, indent=1)


if __name__ == "__main__":
    main()
