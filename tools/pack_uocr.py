import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REVISION = "cb16b920ec2249c4b280f3aa67942e00b5099122"
INDEX = "model.safetensors.index.json"
SOURCE_BYTES = 6687958536
SHARD_SHA256 = {
    "model-00001-of-00002.safetensors": "4c40b740f209fd7682040d4ebf19409208acde5c401ccd2dde426d0f41542f18",
    "model-00002-of-00002.safetensors": "9490b82fa47f89e5110eb5577f8ab1b6694c12121905dbc086ddb10207a4ba0c",
}
JSON_BLOBS = {
    INDEX: "bc164961600a572ed4ff5215eee526d9fe706774",
    "config.json": "a1ea89c4c965d5c5bd5c77b21b928aa710aa7af6",
    "tokenizer.json": "d5909a7c1e63a78be90fe2bde6c8464e6e9e8540",
    "tokenizer_config.json": "e97c1bb98fa1de585d85259b77e4785bf1c195a2",
    "special_tokens_map.json": "ae2383ca05f494aa736e72e6a874332cd2f1c67e",
}
LAYOUTS = {
    "fp16": ("2e4b44271fd9903002cb52fbdddb84cca92054fba0f7a7c8d385b6d0b760f51f",
             (802750464, 584908800, 701890560, 1040793600)),
    "w4g64": ("1f379f1e3b72a0612f349b11592c12599932a302d0bf54d1bf281d275224ec3a",
              (802750464, 584908800, 701890560, 797745152)),
}
HOST_BYTES = 330956800
V2_LAYOUT = ("c7611c3cda036b14524ad0d607f9d9076f551b0cfd124f33e1b24a4da9f04b3a",
             (802750464, 584908800, 701890560, 193613824, HOST_BYTES))
V3_LAYOUTS = {
    4: ("dg2-w4-kv4", "c621dcc9faa5c22aadda2fba1f16f8a113fc0b6a6c56d8a6b9816c44252681d2",
        (230604800, 584908800, 701890560, 193613824, HOST_BYTES), (408, 1056, 1168, 512)),
    2: ("dg2-w2-kv4", "5d4c62a1a79bf1a33833dcf986703181c2aa41557ef9c1d3014ef853268c5a26",
        (230604800, 309657600, 371589120, 193613824, HOST_BYTES), (408, 792, 852, 512)),
}
HEADER = struct.Struct("<8s4I13Q")
ENTRY = struct.Struct("<72s4B5I4Q")
F16, I64, W4G64_DG2, W4G64_SOA_DG2, W2G64_SOA_DG2 = 1, 2, 3, 4, 5
SOA_BITS = {W4G64_SOA_DG2: 4, W2G64_SOA_DG2: 2}
I64_NAME = "model.vision_model.embeddings.position_ids"
ATTENTION_PROJECTIONS = tuple(f"self_attn.{p}_proj.weight" for p in "qkvo")
V3_VISION_WEIGHTS = {"model.projector.layers.weight"} | {
    f"model.sam_model.blocks.{i}.{suffix}" for i in range(12)
    for suffix in ("attn.qkv.weight", "attn.proj.weight", "mlp.lin1.weight", "mlp.lin2.weight")
} | {
    f"model.vision_model.transformer.layers.{i}.{suffix}" for i in range(24)
    for suffix in ("self_attn.qkv_proj.weight", "self_attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight")
}
POOL_CAPACITY_MIB = (1280, 1600, 896, 1224)
GRID_CANDIDATES = sorted(
    {(i, j) for n in range(2, 17) for i in range(1, n + 1) for j in range(1, n + 1) if 2 <= i * j <= 16},
    key=lambda grid: grid[0] * grid[1],
)
HYPERPARAMETERS = {
    "hidden_size": 1280, "intermediate_size": 6848, "num_hidden_layers": 12,
    "num_attention_heads": 10, "num_key_value_heads": 10, "v_head_dim": 128, "vocab_size": 129280,
    "first_k_dense_replace": 1, "n_routed_experts": 64, "n_shared_experts": 2,
    "moe_intermediate_size": 896, "num_experts_per_tok": 6, "rms_norm_eps": 1e-6,
    "sliding_window_size": 128, "bos_token_id": 0, "eos_token_id": 1,
    "routed_scaling_factor": 1.0, "norm_topk_prob": False, "tie_word_embeddings": False,
    "hidden_act": "silu", "scoring_func": "softmax", "topk_method": "greedy",
    "use_mla": False, "attention_bias": False,
}
SPARSE = {
    "image_token_id": 128815, "page_token_id": 128827, "per_page_image_tokens": 273,
    "sparse_block_size": 32, "sparse_index_dim": 128, "sparse_local_block": 4,
    "sparse_main_rope_mode": "page2d", "sparse_rope_mode": "page2d",
    "sparse_main_rope_tok_freq_mode": "resample", "sparse_rope_tok_freq_mode": "resample",
    "sparse_rope_tok_theta": 10000.0, "sparse_rope_page_mod": 2, "sparse_rope_page_pairs": 1,
    "sparse_rope_page_theta": 256.0, "sparse_rope_page_span": 0, "sparse_topk_blocks": 16,
    "dash_topk_blocks": 12, "dash_stage0": "head_cls", "dash_router": "entmax_topk_perlayer",
    "dash_sigma": 1.0, "dash_scaling_factor": 128.0, "dash_prior_floor": 0.0001,
    "dash_scale_per_layer": [128.0] * 12, "dash_floor_per_layer": [0.0001] * 12,
    "sparse_attention_freq": [1] * 12, "image_bucket_constraint": True, "dash_image_only": True,
    "sparse_num_index_heads": 1, "use_sparse_attention": True, "training_stage": "dash",
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def json_object(raw):
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object, parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def reject_constant(value):
    raise ValueError(f"invalid JSON number: {value}")


def git_blob_id(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def load_json(path, allow_unverified):
    raw = path.read_bytes()
    if not allow_unverified and git_blob_id(raw) != JSON_BLOBS[path.name]:
        raise ValueError(f"{path.name} does not match revision {REVISION}")
    return json_object(raw)


def validate_config(config):
    for prefix, actual, expected in (
        ("", config, {"model_type": "unlimited-ocr", "max_position_embeddings": 131072, **HYPERPARAMETERS}),
        ("language_config.", config.get("language_config"), {
            key: val for key, val in HYPERPARAMETERS.items() if key in (
                "hidden_size", "intermediate_size", "moe_intermediate_size", "num_hidden_layers",
                "num_attention_heads", "num_key_value_heads", "vocab_size", "v_head_dim",
                "n_routed_experts", "n_shared_experts", "num_experts_per_tok", "first_k_dense_replace",
                "use_mla", "eos_token_id", "bos_token_id", "sliding_window_size", "topk_method",
            )
        }),
        ("sparse_attention_config.", config.get("sparse_attention_config"), SPARSE),
        ("projector_config.", config.get("projector_config"), {
            "input_dim": 2048, "n_embed": 1280, "projector_type": "linear",
        }),
    ):
        if not isinstance(actual, dict):
            raise ValueError(f"missing config object: {prefix.rstrip('.')}")
        for key, value in expected.items():
            found = actual.get(key)
            if type(found) is not type(value) or found != value:
                raise ValueError(f"config {prefix}{key}: expected {value!r}, got {found!r}")


def tensor_shapes():
    shapes = {
        "lm_head.weight": (129280, 1280), "model.embed_tokens.weight": (129280, 1280),
        "model.image_newline": (1280,), "model.view_seperator": (1280,), "model.norm.weight": (1280,),
        "model.projector.layers.weight": (1280, 2048), "model.projector.layers.bias": (1280,),
    }

    def add(prefix, suffixes):
        shapes.update((prefix + suffix, shape) for suffix, shape in suffixes.items())

    add("model.sam_model.", {
        "pos_embed": (1, 64, 64, 768), "patch_embed.proj.weight": (768, 3, 16, 16),
        "patch_embed.proj.bias": (768,), "neck.0.weight": (256, 768, 1, 1),
        "neck.1.weight": (256,), "neck.1.bias": (256,), "neck.2.weight": (256, 256, 3, 3),
        "neck.3.weight": (256,), "neck.3.bias": (256,),
        "net_2.weight": (512, 256, 3, 3), "net_3.weight": (1024, 512, 3, 3),
    })
    add("model.vision_model.", {
        "embeddings.class_embedding": (1024,), "embeddings.patch_embedding.weight": (1024, 3, 14, 14),
        "embeddings.position_embedding.weight": (257, 1024), "embeddings.position_ids": (1, 257),
        "pre_layrnorm.weight": (1024,), "pre_layrnorm.bias": (1024,),
    })
    for i in range(12):
        rel_pos = (127 if i in (2, 5, 8, 11) else 27, 64)
        add(f"model.sam_model.blocks.{i}.", {
            "attn.qkv.weight": (2304, 768), "attn.qkv.bias": (2304,), "attn.proj.weight": (768, 768),
            "attn.proj.bias": (768,), "attn.rel_pos_h": rel_pos, "attn.rel_pos_w": rel_pos,
            "mlp.lin1.weight": (3072, 768), "mlp.lin1.bias": (3072,),
            "mlp.lin2.weight": (768, 3072), "mlp.lin2.bias": (768,),
            **{f"norm{n}.{p}": (768,) for n in (1, 2) for p in ("weight", "bias")},
        })
        layer = f"model.layers.{i}."
        add(layer, {
            "input_layernorm.weight": (1280,), "post_attention_layernorm.weight": (1280,),
            **dict.fromkeys(ATTENTION_PROJECTIONS, (1280, 1280)),
            **{f"self_attn.{router}.{p}_{kind}.weight": shape
               for router in ("dash_router", "indexer") for p in "qk"
               for kind, shape in (("proj", (128, 1280)), ("norm", (128,)))},
            "self_attn.dash_router.head_cls": (128,),
        })
        mlps = [("mlp.", 6848)] if i == 0 else [
            ("mlp.shared_experts.", 1792), *((f"mlp.experts.{expert}.", 896) for expert in range(64)),
        ]
        if i:
            shapes[layer + "mlp.gate.weight"] = (64, 1280)
        for name, width in mlps:
            add(layer + name, {
                "gate_proj.weight": (width, 1280), "up_proj.weight": (width, 1280),
                "down_proj.weight": (1280, width),
            })
    for i in range(24):
        add(f"model.vision_model.transformer.layers.{i}.", {
            "self_attn.qkv_proj.weight": (3072, 1024), "self_attn.qkv_proj.bias": (3072,),
            "self_attn.out_proj.weight": (1024, 1024), "self_attn.out_proj.bias": (1024,),
            "mlp.fc1.weight": (4096, 1024), "mlp.fc1.bias": (4096,),
            "mlp.fc2.weight": (1024, 4096), "mlp.fc2.bias": (1024,),
            **{f"layer_norm{n}.{p}": (1024,) for n in (1, 2) for p in ("weight", "bias")},
        })
    return shapes


@dataclass(frozen=True)
class TensorEntry:
    name: str
    shape: tuple[int, ...]
    pool: int
    dtype: int
    offset: int
    size: int

    def encode(self):
        rank = len(self.shape)
        return ENTRY.pack(
            self.name.encode("ascii"), rank, self.dtype, self.pool,
            2 if self.dtype in SOA_BITS else int(self.dtype == W4G64_DG2),
            *self.shape, *([1] * (4 - rank)), 0, self.offset, self.size, 0, 0,
        )


def align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def source_size(name, shape):
    return math.prod(shape) * (8 if name == I64_NAME else 2)


def plan_layout(index, lm_head_dtype, format_version=1, moe_bits=4):
    weight_map = index.get("weight_map")
    metadata = index.get("metadata")
    if not isinstance(weight_map, dict) or not isinstance(metadata, dict) or metadata.get("total_size") != SOURCE_BYTES:
        raise ValueError("invalid safetensors index or unexpected total_size")
    shapes = tensor_shapes()
    missing, excess = shapes.keys() - weight_map.keys(), weight_map.keys() - shapes.keys()
    if missing or excess:
        raise ValueError(f"index tensor mismatch: missing {sorted(missing)[:5]}, unexpected {sorted(excess)[:5]}")
    if not all(isinstance(shard, str) and shard in SHARD_SHA256 for shard in weight_map.values()):
        raise ValueError("unexpected safetensors shard name")
    if set(weight_map.values()) != SHARD_SHA256.keys():
        raise ValueError("index must reference both official shards")
    if sum(source_size(name, shape) for name, shape in shapes.items()) != SOURCE_BYTES:
        raise ValueError("unexpected source tensor byte count")
    batched = format_version >= 2
    v3 = format_version == 3
    expected_counts = (477, 960, 1152, 181, 1) if batched else (477, 960, 1152, 230)
    ends = [0] * len(expected_counts)
    entries = {}
    digest = hashlib.sha256()
    for name in sorted(weight_map):
        layer_tensor = name.split(".", 3)[3] if name.startswith("model.layers.") else ""
        if batched and layer_tensor.startswith("self_attn.indexer."):
            continue
        shape = shapes[name]
        if name.startswith(("model.sam_model.", "model.vision_model.", "model.projector.")) or name in (
                "model.view_seperator", "model.image_newline"):
            pool = 0
        elif layer_tensor.startswith("mlp.experts."):
            pool = 1 if int(name.split(".")[2]) <= 5 else 2
        elif batched and name == "model.embed_tokens.weight":
            pool = 4
        else:
            pool = 3
        experts = pool in (1, 2)
        if (experts or (name == "lm_head.weight" and (batched or lm_head_dtype == "w4g64"))
                or (batched and (layer_tensor in ATTENTION_PROJECTIONS
                                 or layer_tensor.startswith("mlp.shared_experts.")
                                 or name.startswith("model.layers.0.mlp.")))
                or (v3 and name in V3_VISION_WEIGHTS)):
            tiles = (align(shape[0], 8) // 8) * (align(shape[1], 64) // 64)
            if v3:
                dtype = W2G64_SOA_DG2 if experts and moe_bits == 2 else W4G64_SOA_DG2
                size = align(16 * tiles, 256) + tiles * 64 * SOA_BITS[dtype]
            else:
                dtype = W4G64_DG2
                size = tiles * 272
        else:
            dtype = I64 if name == I64_NAME else F16
            size = source_size(name, shape)
        offset = align(ends[pool], 256)
        entries[name] = TensorEntry(name, shape, pool, dtype, offset, size)
        ends[pool] = offset + size
        digest.update(entries[name].encode() if v3 else f"{name}\t{pool}\t{offset}\t{size}\n".encode("ascii"))
    segment_bytes = tuple(align(end, 4096) for end in ends)
    counts = Counter(entry.pool for entry in entries.values())
    checksum = digest.hexdigest()
    expected_layout = (V3_LAYOUTS[moe_bits][1:3] if v3
                       else V2_LAYOUT if batched else LAYOUTS[lm_head_dtype])
    if ((checksum, segment_bytes) != expected_layout
            or tuple(counts[p] for p in range(len(ends))) != expected_counts):
        raise ValueError(f"unexpected v{format_version} {lm_head_dtype} layout: SHA256 {checksum}, segments {segment_bytes}")
    return entries, segment_bytes, checksum


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError(f"truncated file: {stream.name}")
    return data


def shard_entries(stream, expected):
    prefix = read_exact(stream, 8)
    length, = struct.unpack("<Q", prefix)
    if not 0 < length <= 16 << 20:
        raise ValueError(f"{stream.name}: invalid safetensors header size")
    raw = read_exact(stream, length)
    header = json_object(raw)
    header.pop("__metadata__", None)
    if header.keys() != expected.keys():
        raise ValueError(f"{stream.name}: unexpected or missing tensors")
    order = []
    for name, spec in header.items():
        expected_shape = expected[name]
        expected_dtype = "I64" if name == I64_NAME else "BF16"
        size = source_size(name, expected_shape)
        if not isinstance(spec, dict):
            raise ValueError(f"{name}: invalid safetensors entry")
        shape, offsets = spec.get("shape"), spec.get("data_offsets")
        if (spec.get("dtype") != expected_dtype or not isinstance(shape, list)
                or any(type(dim) is not int for dim in shape) or tuple(shape) != expected_shape):
            raise ValueError(f"{name}: expected {expected_dtype}{expected_shape}")
        if (not isinstance(offsets, list) or len(offsets) != 2 or any(type(i) is not int for i in offsets)
                or offsets[0] < 0 or offsets[1] - offsets[0] != size):
            raise ValueError(f"{name}: invalid data offsets")
        order.append((offsets[0], name, size))
    order.sort(key=lambda item: item[0])
    end = 0
    for offset, name, size in order:
        if offset != end:
            raise ValueError(f"{name}: overlapping or noncontiguous safetensors data")
        end += size
    if 8 + length + end != os.fstat(stream.fileno()).st_size:
        raise ValueError(f"{stream.name}: file length does not match safetensors header")
    return [(name, size) for _, name, size in order], hashlib.sha256(prefix + raw)


def dg2_groups(weights):
    import numpy as np

    n, k = weights.shape
    padded_n, padded_k = align(n, 8), align(k, 64)
    if (n, k) != (padded_n, padded_k):
        weights = np.pad(weights, ((0, padded_n - n), (0, padded_k - k)))
    return weights.reshape(padded_n // 8, 8, padded_k // 64, 64).transpose(0, 2, 1, 3)


def pack_w4g64_dg2(weights):
    import numpy as np

    groups = dg2_groups(weights)
    scales_fp32 = np.maximum(0, np.maximum(groups.max(axis=-1) / 7, -groups.min(axis=-1) / 8))
    with np.errstate(over="ignore"):
        scales = scales_fp32.astype("<f2")
    if not np.isfinite(scales).all():
        raise ValueError("W4 group scale is nonfinite or overflows FP16")
    zero = scales == 0
    scales[zero] = 0
    scales[zero & np.any(groups != 0, axis=-1)] = np.nextafter(np.float16(0), np.float16(1))
    step = np.where(scales == 0, np.float32(1), scales.astype(np.float32))[..., None]
    quant = (np.rint(groups / step).clip(-8, 7).astype(np.int8) & 15).view(np.uint8)
    tile = np.empty((*scales.shape[:2], 272), dtype=np.uint8)
    tile[..., :16] = np.ascontiguousarray(scales).view(np.uint8).reshape(*scales.shape[:2], 16)
    payload = quant[..., ::2] | (quant[..., 1::2] << 4)
    tile[..., 16:] = payload.swapaxes(-1, -2).reshape(*scales.shape[:2], 256)
    return tile


def w_soa_dg2_planes(weights, bits):
    import numpy as np

    groups = dg2_groups(weights)
    lo = -(1 << (bits - 1))
    hi = -lo - 1
    with np.errstate(over="ignore"):
        scales = np.maximum(0, np.maximum(groups.max(axis=-1).astype(np.float64) / hi,
                                          groups.min(axis=-1).astype(np.float64) / lo)).astype("<f2")
    if not np.isfinite(scales).all():
        raise ValueError("SoA group scale is nonfinite or overflows FP16")
    zero = scales == 0
    scales[zero] = 0
    scales[zero & np.any(groups != 0, axis=-1)] = np.nextafter(np.float16(0), np.float16(1))
    step = np.where(scales == 0, np.float32(1), scales.astype(np.float32))[..., None]
    quant = (np.rint(groups / step).clip(lo, hi).astype(np.int8) & ((1 << bits) - 1)).view(np.uint8)
    per_byte = 8 // bits
    payload = quant[..., ::per_byte].copy()
    for field in range(1, per_byte):
        payload |= quant[..., field::per_byte] << (bits * field)
    return scales.tobytes(), payload.swapaxes(-1, -2).tobytes()


def pack_w_soa_dg2(weights, bits):
    if bits not in (2, 4):
        raise ValueError("SoA weights require 2 or 4 bits")
    scales, payload = w_soa_dg2_planes(weights, bits)
    return scales + bytes(-len(scales) % 256) + payload


def write_soa_tensor(source, output, digest, entry):
    import numpy as np

    n, k = entry.shape
    bits = SOA_BITS[entry.dtype]
    row_chunk = max(8, ((4 << 20) // (2 * k)) // 8 * 8)

    def chunks():
        for row in range(0, n, row_chunk):
            raw = read_exact(source, min(row_chunk, n - row) * k * 2)
            digest.update(raw)
            yield (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(-1, k)

    start = output.tell()
    if n <= row_chunk:
        output.write(pack_w_soa_dg2(next(chunks()), bits))
    else:
        with tempfile.TemporaryFile() as payload:
            for weights in chunks():
                scales, data = w_soa_dg2_planes(weights, bits)
                output.write(scales)
                payload.write(data)
            output.write(bytes((start - output.tell()) % 256))
            payload.seek(0)
            shutil.copyfileobj(payload, output, length=4 << 20)
    written = output.tell() - start
    if written != entry.size:
        raise ValueError(f"{entry.name}: wrong packed size {written}, expected {entry.size}")


def write_tensor(source, output, digest, entry, source_bytes):
    import numpy as np

    if entry is not None and entry.dtype in SOA_BITS:
        write_soa_tensor(source, output, digest, entry)
        return
    if entry is not None and entry.dtype == W4G64_DG2:
        n, k = entry.shape
        row_chunk = max(8, ((4 << 20) // (2 * k)) // 8 * 8)
        chunks = (min(row_chunk, n - row) * k * 2 for row in range(0, n, row_chunk))
    else:
        chunks = (min(4 << 20, source_bytes - offset) for offset in range(0, source_bytes, 4 << 20))
    written = 0
    for size in chunks:
        raw = read_exact(source, size)
        digest.update(raw)
        if entry is None:
            continue
        if entry.dtype == I64:
            written += output.write(raw)
            continue
        weights = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        if not np.isfinite(weights).all():
            raise ValueError(f"{entry.name}: nonfinite weight")
        if entry.dtype == W4G64_DG2:
            data = pack_w4g64_dg2(weights.reshape(-1, k))
        else:
            with np.errstate(over="ignore"):
                data = weights.astype("<f2")
            if not np.isfinite(data).all():
                raise ValueError(f"{entry.name}: weight overflows FP16")
        written += output.write(memoryview(data).cast("B"))
    if entry is not None and written != entry.size:
        raise ValueError(f"{entry.name}: wrong packed size {written}, expected {entry.size}")


def write_package(path, model_dir, weight_map, entries, segment_bytes, metadata, allow_unverified, format_version):
    json_off = HEADER.size + ENTRY.size * len(entries)
    data_off = align(json_off + len(metadata), 4096)
    file_bytes = data_off + sum(segment_bytes)
    pool_bases = [data_off + sum(segment_bytes[:p]) for p in range(len(segment_bytes))]
    host_bytes = segment_bytes[4] if format_version >= 2 else 0
    shapes = tensor_shapes()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as output:
        try:
            output.write(HEADER.pack(
                f"UOCRXE0{format_version}".encode("ascii"), format_version, HEADER.size, ENTRY.size, len(entries),
                HEADER.size, json_off, len(metadata), data_off, file_bytes, *segment_bytes[:4], host_bytes, 0, 0, 0,
            ))
            for entry in entries.values():
                output.write(entry.encode())
            output.write(metadata)
            output.truncate(file_bytes)
            for shard, expected_hash in SHARD_SHA256.items():
                expected = {name: shapes[name] for name, source in weight_map.items() if source == shard}
                with (model_dir / shard).open("rb") as source:
                    order, digest = shard_entries(source, expected)
                    for name, size in order:
                        entry = entries.get(name)
                        if entry is not None:
                            output.seek(pool_bases[entry.pool] + entry.offset)
                        write_tensor(source, output, digest, entry, size)
                if digest.hexdigest() != expected_hash and not allow_unverified:
                    raise ValueError(f"{shard} does not match revision {REVISION}")
            output.close()
            os.replace(output.name, path)
        finally:
            Path(output.name).unlink(missing_ok=True)


def pack(args):
    v2 = args.format == "v2"
    v3 = args.format == "v3"
    format_version = int(args.format[1:])
    moe_bits = args.moe_bits or 4
    lm_head_dtype = args.lm_head_dtype or ("w4g64_soa" if v3 else "w4g64" if v2 else "fp16")
    index = load_json(args.model_dir / INDEX, args.allow_unverified_revision)
    if not args.dry_run_layout or (args.model_dir / "config.json").is_file():
        config = load_json(args.model_dir / "config.json", args.allow_unverified_revision)
        validate_config(config)
    entries, segment_bytes, checksum = plan_layout(index, lm_head_dtype, format_version, moe_bits)
    pool_bytes = segment_bytes[:4]
    kv_slots = 65536 if v3 else 32768 if v2 else 16384
    capacities = V3_LAYOUTS[moe_bits][3] if v3 else (960, 1052, 1164, 724) if v2 else POOL_CAPACITY_MIB
    report = {
        "lm_head_dtype": lm_head_dtype, "tensor_count": len(entries),
        "pool_bytes": pool_bytes, "offset_manifest_sha256": checksum,
    }
    if v2 or v3:
        report.update(format_version=format_version, host_bytes=segment_bytes[4], kv_slots=kv_slots)
    if v3:
        report.update(v3_profile=V3_LAYOUTS[moe_bits][0], moe_bits=moe_bits, kv_bits=4, pool_capacity_mib=capacities)
    if not args.dry_run_layout:
        output = args.output.resolve()
        if output.parent == args.model_dir.resolve() and output.name in JSON_BLOBS.keys() | SHARD_SHA256.keys():
            raise ValueError("output cannot replace a checkpoint input")
        metadata = {
            "model_revision": REVISION if not args.allow_unverified_revision else "unverified",
            "config": config, "grid_candidates": GRID_CANDIDATES, **report,
            "hyperparameters": {
                **HYPERPARAMETERS, **SPARSE, "kv_slots": kv_slots, "base_size": 1024, "tile_size": 640,
                "pad_rgb": [127, 127, 127], "sam_mlp_width": 3072, "sam_global_layers": [2, 5, 8, 11],
            },
            "pool_capacity_mib": capacities,
        }
        if v2:
            metadata["kv_regions"] = {
                "K8": [1, pool_bytes[1], 1088225280], "KScale": [1, 1088225280, 1100808192],
                "V8": [2, pool_bytes[2], 1205207040], "VScale": [2, 1205207040, 1217789952],
                "IndexK": [3, pool_bytes[3], 294277120], "KBar": [3, 294277120, 300568576],
            }
        elif not v3:
            metadata["pool_static_regions"] = {
                "K": [1, pool_bytes[1], 480 << 20], "V": [1, pool_bytes[1] + (480 << 20), 480 << 20],
                "indexK": [2, pool_bytes[2], 96 << 20], "KBar": [2, pool_bytes[2] + (96 << 20), 3 << 20],
            }
        for name in ("tokenizer", "tokenizer_config", "special_tokens_map"):
            metadata[name] = load_json(args.model_dir / f"{name}.json", args.allow_unverified_revision)
        if not isinstance(metadata["tokenizer"].get("model"), dict):
            raise ValueError("tokenizer.json lacks its model object")
        write_package(output, args.model_dir, index["weight_map"], entries, segment_bytes,
                      json.dumps(metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8"),
                      args.allow_unverified_revision, format_version)
    print(json.dumps(report, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description="Pack the pinned Unlimited-OCR-2 checkpoint as .uocr.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--format", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--lm-head-dtype", choices=(*LAYOUTS, "w4g64_soa"))
    parser.add_argument("--moe-bits", type=int, choices=(4, 2), help="v3 expert precision (default: 4)")
    parser.add_argument("--allow-unverified-revision", action="store_true",
                        help="allow content hashes to differ; tensor schema and layout are still strict")
    parser.add_argument("--dry-run-layout", action="store_true", help="verify layout using only the index")
    args = parser.parse_args()
    if args.output is None and not args.dry_run_layout:
        parser.error("--output is required unless --dry-run-layout is set")
    if args.format == "v2" and args.lm_head_dtype == "fp16":
        parser.error("--format v2 requires --lm-head-dtype w4g64")
    if args.format == "v3" and args.lm_head_dtype not in (None, "w4g64_soa"):
        parser.error("--format v3 requires --lm-head-dtype w4g64_soa")
    if args.format != "v3" and args.lm_head_dtype == "w4g64_soa":
        parser.error("--lm-head-dtype w4g64_soa requires --format v3")
    if args.format != "v3" and args.moe_bits is not None:
        parser.error("--moe-bits requires --format v3")
    try:
        pack(args)
    except (OSError, ValueError, ImportError) as error:
        sys.exit(f"pack_uocr: {error}")


if __name__ == "__main__":
    main()
