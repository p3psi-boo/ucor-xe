import argparse
import ast
import hashlib
import importlib
import inspect
import json
import os
import subprocess
import sys
import textwrap
import types
from contextlib import ExitStack
from pathlib import Path

sys.dont_write_bytecode = True

from pack_uocr import (
    GRID_CANDIDATES,
    INDEX,
    JSON_BLOBS,
    REVISION,
    SHARD_SHA256,
    W4G64_DG2,
    git_blob_id,
    load_json,
    pack_w4g64_dg2,
    plan_layout,
    shard_entries,
    validate_config,
)

SOURCE_BLOBS = {
    "_sparse_base_impl.py": "3291637638c1366b7b6cd20fd53b6efafcea8a65",
    "configuration_deepseek_v2.py": "1c28cf39e8b821ec2623d3762f08ffd77050e8f8",
    "conversation.py": "65c295e81cd804080ec238b31d1922f33e1f9405",
    "dash_attention.py": "891d2ff7b5f9dc282cf702f34d7d2cfd69528011",
    "deepencoder.py": "6b10ea1b896cffb8e6cfb4d799d4b11479d519b8",
    "modeling_deepseekv2.py": "6cf69a31cbfb09f8d9d54fba51af21ebffc695dc",
    "modeling_unlimitedocr.py": "2a717b55c0509995978d0a1e78802a997c26660e",
    "packing_patch.py": "f01b4bd31cffe43135a8b86d5436f04d3a69146b",
    "sparse_gather_e2e_triton.py": "021575ce952bbded01bbfa99eb95641d271cad7d",
    "sparse_gather_triton.py": "6621872e78cd318e4bb55aa70c1c8813973c78e7",
}
REFERENCES = ("hf_bf16", "engine_fp16_reference", "w4_dequant_reference")
KEY_LAYERS = (0, 1, 11)


def verified_checkpoint(model_dir, head_dtype):
    index = load_json(model_dir / INDEX, False)
    config = load_json(model_dir / "config.json", False)
    validate_config(config)
    for filename in JSON_BLOBS.keys() - {INDEX, "config.json"}:
        load_json(model_dir / filename, False)
    for filename, expected in SOURCE_BLOBS.items():
        if git_blob_id((model_dir / filename).read_bytes()) != expected:
            raise ValueError(f"{filename} does not match revision {REVISION}")
    weights, _, _ = plan_layout(index, head_dtype)
    for filename, expected in SHARD_SHA256.items():
        with (model_dir / filename).open("rb") as source:
            shard_entries(source, {name: weights[name] for name, shard in index["weight_map"].items()
                                   if shard == filename})
            source.seek(0)
            if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                raise ValueError(f"{filename} does not match revision {REVISION}")
    return weights


def synthetic_page(width, height, page):
    from PIL import Image, ImageDraw, ImageFont

    font = subprocess.check_output(
        ["fc-match", "-f", "%{file}\n%{index}", ":lang=zh-cn:charset=6587"], text=True,
    ).splitlines()
    if len(font) != 2 or not Path(font[0]).is_file():
        raise ValueError("synthetic pages require a Chinese font discoverable by Fontconfig")
    image = Image.new("RGB", (width, height), (249, 248, 243))
    draw = ImageDraw.Draw(image)

    def font_at(size):
        return ImageFont.truetype(font[0], round(size * width / 640), index=int(font[1]))

    def point(x, y):
        return round(x * width / 640), round(y * height / 900)

    ink, accent = (28, 35, 46), (28, 72, 101)
    draw.rectangle([point(0, 0), point(640, 18)], fill=accent)
    draw.text(point(42, 51), "向量、权重与误差", font=font_at(38), fill=ink)
    draw.text(point(43, 106), "Lab Notes  /  Measurement & Verification", font=font_at(23), fill=accent)
    draw.line([point(43, 153), point(597, 153)], fill=accent, width=2)
    for i, line in enumerate((
        "本页记录样本的测量值、计算式与复核结果。",
        "Each row reports the mean of four observations.",
        "我们先计算平均值，再比较预测误差。",
        "Keep the original signs and preserve row order.",
    )):
        draw.text(point(43, 177 + 32 * i), line, font=font_at(19), fill=ink)
    draw.rounded_rectangle([point(43, 329), point(597, 465)], radius=12, fill=(226, 235, 237))
    for i, line in enumerate((
        "表一：均值和均方误差  /  Equations",
        "μ = (x₁ + x₂ + x₃ + x₄) / 4",
        "MSE = (1/n) · Σ (yᵢ − ŷᵢ)²",
        "P(A | B) = P(A ∩ B) / P(B)",
    )):
        draw.text(point(62, 337 + 29 * i), line, font=font_at(20), fill=ink)
    rows = [
        ("组别 Group", "均值 Mean", "误差 Error"),
        ("A  对照组", f"{12.50 + page:.2f}", "−0.03"),
        ("B  处理组", f"{8.25 + page:.2f}", "+0.07"),
        ("C  复核组", f"{5.75 + page:.2f}", "0.00"),
    ]
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            x, y = 43 + j * 185, 510 + i * 45
            draw.rectangle([point(x, y), point(x + 185, y + 45)], outline=accent, width=2,
                           fill=(226, 235, 237) if i == 0 else (255, 255, 255))
            draw.text(point(x + 10, y + 9), value, font=font_at(20), fill=ink)
    draw.text(point(43, 728), "注：所有结果保留两位小数。", font=font_at(19), fill=ink)
    draw.text(point(43, 761), "Checked against the original document.", font=font_at(18), fill=ink)
    draw.line([point(43, 823), point(597, 823)], fill=accent, width=2)
    draw.text(point(320, 843), f"第 {page} 页  /  Page {page}", font=font_at(18), fill=accent, anchor="mt")
    return image


def documents(paths):
    from PIL import Image, ImageSequence

    if paths is None:
        yield "dynamic_single", [synthetic_page(840, 1260, 1)]
        yield "base_multi", [synthetic_page(640, 900, 1), synthetic_page(640, 900, 2)]
        return
    pages = []
    for path in paths:
        if path.suffix.lower() == ".pdf":
            import pymupdf

            with pymupdf.open(path) as document:
                for page in document:
                    pix = page.get_pixmap(dpi=144, colorspace=pymupdf.csRGB, alpha=False)
                    pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        else:
            with Image.open(path) as image:
                pages.extend(frame.convert("RGB") for frame in ImageSequence.Iterator(image))
    if not pages:
        raise ValueError("no input pages")
    yield "external", pages


class ForwardProbes(ast.NodeTransformer):
    def __init__(self, after_assign, before_return, device_scatter, fp16_pixels):
        self.after_assign = after_assign
        self.before_return = before_return
        self.device_scatter = device_scatter
        self.fp16_pixels = fp16_pixels
        self.sites = {}

    def visit_Assign(self, node):
        self.generic_visit(node)
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in self.after_assign:
                self.sites[target.id] = self.sites.get(target.id, 0) + 1
                call = ast.parse(self.after_assign[target.id]).body[0]
                return [node, ast.copy_location(call, node)]
        return node

    def visit_Return(self, node):
        self.generic_visit(node)
        if self.before_return and isinstance(node.value, ast.Tuple):
            self.sites["return"] = self.sites.get("return", 0) + 1
            return [ast.copy_location(ast.parse(self.before_return).body[0], node), node]
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if (self.device_scatter and isinstance(node.func, ast.Attribute) and node.func.attr == "cuda"
                and not node.args and not node.keywords):
            self.sites["cuda"] = self.sites.get("cuda", 0) + 1
            return node.func.value
        return node

    def visit_Attribute(self, node):
        if (self.fp16_pixels and isinstance(node.value, ast.Name) and node.value.id == "torch"
                and node.attr == "bfloat16"):
            self.sites["bfloat16"] = self.sites.get("bfloat16", 0) + 1
            node.attr = "float16"
        return self.generic_visit(node)


def instrument(function, capture, sites, *, after_assign=None, before_return=None, device_scatter=False,
               fp16_pixels=False):
    original = inspect.unwrap(function)
    source = textwrap.dedent(inspect.getsource(original))
    probe = ForwardProbes(after_assign or {}, before_return, device_scatter, fp16_pixels)
    tree = probe.visit(ast.parse(source))
    if probe.sites != sites:
        raise ValueError(f"official forward probe sites changed: {original.__name__}: {probe.sites}")
    global_vars = original.__globals__
    global_vars["_uocr_golden_capture"] = capture
    namespace = {}
    exec(compile(ast.fix_missing_locations(tree), inspect.getsourcefile(original), "exec"), global_vars, namespace)
    return namespace[original.__name__]


class Trace:
    def __init__(self, model, np, torch, stack):
        self.np, self.torch = np, torch
        self.arrays = {}
        self.forward_count = 0
        self.logits_count = 0
        self.views = {}
        self.rgb = []
        self.grid_candidates = []
        self.selected_grids = []
        self.assembled = 0
        self.step = "prefill"
        self.layer = 0

        def forward_start(_module, _args, kwargs):
            self.step = "prefill" if self.forward_count == 0 else f"decode_{self.forward_count - 1:03d}"
            self.forward_count += 1
            self.put(f"{self.step}_input_ids", kwargs["input_ids"][0])
            self.put(f"{self.step}_qpos", kwargs["position_ids"][0])

        def vision_hook(stage, value):
            index = self.views.get(stage, 0)
            self.views[stage] = index + 1
            self.put(f"view_batch_{index:02d}_{stage}", value)

        def logits_hook(_module, _args, value):
            scores, ids = value[0, -1].float().topk(16, sorted=True)
            self.put(f"logits_{self.logits_count:03d}_ids", ids)
            self.put(f"logits_{self.logits_count:03d}_values", scores)
            self.logits_count += 1

        def projector_hook(_module, args, value):
            vision_hook("projector_input_clip_sam", args[0])
            vision_hook("projector_output", value)

        def add(handle):
            stack.callback(handle.remove)

        add(model.model.register_forward_pre_hook(forward_start, with_kwargs=True))
        add(model.lm_head.register_forward_hook(logits_hook))
        add(model.model.sam_model.register_forward_hook(lambda m, a, y: vision_hook("sam_nchw", y)))
        add(model.model.vision_model.register_forward_hook(lambda m, a, y: vision_hook("clip_with_cls", y)))
        add(model.model.projector.register_forward_hook(projector_hook))
        for i, layer in enumerate(model.model.layers):
            def attn_start(_module, _args, layer_index=i):
                self.layer = layer_index

            def coords(branch, args, i):
                self.put(f"layer_{i:02d}_{self.step}_{branch}_rope_tok_page",
                         self.torch.stack((args[1][0], args[2][0]), dim=-1))

            add(layer.self_attn.register_forward_pre_hook(attn_start))
            add(layer.self_attn.rotary_emb_2d_main.register_forward_pre_hook(
                lambda m, a, i=i: coords("main", a, i)
            ))
            add(layer.self_attn.indexer.rotary_emb_2d.register_forward_pre_hook(
                lambda m, a, i=i: coords("dash", a, i)
            ))
            if i:
                def moe_gate(_module, _args, result, i=i):
                    self.put(f"layer_{i:02d}_{self.step}_moe_ids", result[0])
                    self.put(f"layer_{i:02d}_{self.step}_moe_weights", result[1])

                add(layer.mlp.gate.register_forward_hook(moe_gate))
            if i in KEY_LAYERS:
                add(layer.register_forward_hook(
                    lambda m, a, y, i=i: self.put(f"layer_{i:02d}_{self.step}_hidden", y[0][0])
                ))

    def put(self, key, value):
        if key in self.arrays:
            raise ValueError(f"duplicate golden tensor {key}")
        if isinstance(value, self.torch.Tensor):
            value = value.detach()
            if value.is_floating_point():
                value = value.float()
            elif value.dtype == self.torch.int64:
                value = value.to(self.torch.int32)
            value = value.cpu().numpy()
        if value.dtype.kind == "f" and not self.np.isfinite(value).all():
            raise ValueError(f"nonfinite golden tensor {key}")
        self.arrays[key] = self.np.ascontiguousarray(value)

    def capture(self, kind, *values):
        if kind == "assembled":
            self.put(f"page_{self.assembled:02d}_visual_embedding", values[0])
            self.assembled += 1
            return
        prefix = f"layer_{self.layer:02d}_{self.step}_"
        if kind == "kbar":
            kbar, index_k = values
            self.put(prefix + "kbar", kbar[0])
            self.put(prefix + "index_k", index_k[0] if self.step == "prefill" else index_k[0, -1:])
        elif kind == "top16":
            ids, scores, valid, prior, block_scores, candidates = values
            self.put(prefix + "dash_top16_ids", ids[0])
            self.put(prefix + "dash_top16_scores", scores[0])
            self.put(prefix + "dash_top16_valid", valid[0])
            self.put(prefix + "dash_top16_prior", prior[0])
            self.put(prefix + "dash_block_scores", block_scores[0])
            self.put(prefix + "dash_candidates", candidates[0])
        elif kind == "top12":
            ids, bias, valid = values
            self.put(prefix + "dash_top12_ids", self.torch.where(valid, ids, -1)[0])
            self.put(prefix + "dash_top12_bias", bias[0])
            self.put(prefix + "dash_top12_valid", valid[0])

    def validate_pixels(self, pages, mask, grid):
        from PIL import Image, ImageOps

        cursor = 0
        batches = []
        if [pair for pair in grid if pair != (1, 1)] != self.selected_grids:
            raise ValueError("official preprocessing grid does not match the observed dynamic crop")
        if self.grid_candidates and self.grid_candidates != GRID_CANDIDATES:
            raise ValueError("official dynamic crop candidate order differs from the package")
        for i, ((w, h), page) in enumerate(zip(grid, pages, strict=True)):
            prefix = f"page_{i:02d}"
            padded = ImageOps.pad(page, (1024, 1024), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
            self.put(prefix + "_original_rgb8", self.np.array(page))
            exact = self.rgb[cursor]
            cursor += 1
            if not self.np.array_equal(exact, self.np.asarray(padded)):
                raise ValueError(f"{prefix}: incorrect official global RGB8")
            self.put(prefix + "_global_rgb8", exact)
            if (w, h) != (1, 1):
                canvas = page.resize((640 * w, 640 * h), resample=Image.Resampling.BICUBIC)
                tiles = []
                for y in range(h):
                    for x in range(w):
                        exact = self.rgb[cursor]
                        cursor += 1
                        expected = canvas.crop((640 * x, 640 * y, 640 * (x + 1), 640 * (y + 1)))
                        if not self.np.array_equal(exact, self.np.asarray(expected)):
                            raise ValueError(f"{prefix}: incorrect official local RGB8 at {x},{y}")
                        tiles.append(exact)
                self.put(prefix + "_local_rgb8", self.np.stack(tiles))
                batches.append({"page": i, "kind": "local", "views": len(tiles)})
            batches.append({"page": i, "kind": "global", "views": 1})
            length = 273 if (w, h) == (1, 1) else 273 + 10 * h * (10 * w + 1)
            if self.arrays[prefix + "_visual_embedding"].shape != (length, 1280):
                raise ValueError(f"{prefix}: vision sequence length does not match grid")
        if cursor != len(self.rgb) or self.assembled != len(pages) or self.views != dict.fromkeys(
                ("sam_nchw", "clip_with_cls", "projector_input_clip_sam", "projector_output"), len(batches)):
            raise ValueError("incomplete or misaligned visual trace")
        for i, batch in enumerate(batches):
            prefix = f"view_batch_{i:02d}_"
            n, side = batch["views"], 10 if batch["kind"] == "local" else 16
            for stage, shape in (
                ("sam_nchw", (n, 1024, side, side)), ("clip_with_cls", (n, side * side + 1, 1024)),
                ("projector_input_clip_sam", (n, side * side, 2048)), ("projector_output", (n, side * side, 1280)),
            ):
                if self.arrays[prefix + stage].shape != shape:
                    raise ValueError(f"{prefix}{stage}: unexpected feature dimensions")
        if int(mask.sum()) != sum(self.arrays[f"page_{i:02d}_visual_embedding"].shape[0] for i in range(len(pages))):
            raise ValueError("vision sequence does not match the prompt mask")
        return batches

    def validate_language(self, result, eos):
        observed = self.arrays["prefill_input_ids"]
        ids = result["token_ids"]
        stopped = result["finish_reason"] == "stop"
        if observed.tolist() != result["prompt_token_ids"] or self.forward_count != len(ids) + 1:
            raise ValueError("official prompt or decode input trace is incomplete")
        if self.logits_count != len(ids) + int(stopped):
            raise ValueError("official LM head trace does not match generated tokens")
        self.put("generated_token_ids", self.np.asarray(ids, dtype=self.np.int32))
        self.put("selected_token_ids", self.np.asarray([*ids, *([eos] if stopped else [])], dtype=self.np.int32))
        for call in range(self.forward_count):
            phase = "prefill" if call == 0 else f"decode_{call - 1:03d}"
            qpos = self.arrays[f"{phase}_qpos"]
            if call and (self.arrays[f"{phase}_input_ids"].tolist() != [ids[call - 1]]
                         or qpos.tolist() != [observed.size + call - 1]):
                raise ValueError(f"{phase}: invalid decode query")
            blocks = (int(qpos[-1]) + 32) // 32
            for layer in range(12):
                prefix = f"layer_{layer:02d}_{phase}_"
                main = self.arrays[prefix + "main_rope_tok_page"]
                dash = self.arrays[prefix + "dash_rope_tok_page"]
                if main.shape != (qpos.size, 2) or not self.np.array_equal(main, dash):
                    raise ValueError(f"{prefix}: invalid RoPE coordinates")
                if self.arrays[prefix + "kbar"].shape != (blocks, 128):
                    raise ValueError(f"{prefix}: invalid KBar shape")
                if self.arrays[prefix + "dash_top16_ids"].shape != (qpos.size, min(16, blocks)):
                    raise ValueError(f"{prefix}: invalid DASH top-16 shape")
                if self.arrays[prefix + "dash_top12_ids"].shape != (qpos.size, min(12, blocks)):
                    raise ValueError(f"{prefix}: invalid DASH top-12 shape")
                if layer and self.arrays[prefix + "moe_ids"].shape != (qpos.size, 6):
                    raise ValueError(f"{prefix}: invalid MoE top-6 shape")


def export_document(model, tokenizer, official, overlay, pages, args, np, torch):
    with ExitStack() as stack:
        trace = Trace(model, np, torch, stack)

        def patch(module, attr, replacement):
            original = getattr(module, attr)
            setattr(module, attr, replacement)
            stack.callback(setattr, module, attr, original)
            return original

        def transform(self, image):
            trace.rgb.append(np.array(image, dtype=np.uint8))
            return original_transform(self, image)

        def select_grid(aspect_ratio, candidates, width, height, image_size):
            trace.grid_candidates = [tuple(candidate) for candidate in candidates]
            selected = original_grid(aspect_ratio, candidates, width, height, image_size)
            trace.selected_grids.append(selected)
            return selected

        def build_inputs(*build_args, **build_kwargs):
            ids, images, mask, grid = original_build(*build_args, **build_kwargs)
            trace.put("image_seq_mask", mask)
            trace.put("grid", grid)
            return ids, images, mask, grid

        original_transform = patch(official.BasicImageTransform, "__call__", transform)
        original_grid = patch(official, "find_closest_aspect_ratio", select_grid)
        if args.reference != "hf_bf16":
            patch(official, "_uocr_build_inputs", instrument(
                official._uocr_build_inputs, trace.capture, {"bfloat16": 3}, fp16_pixels=True,
            ))
        original_build = patch(official, "_uocr_build_inputs", build_inputs)
        for target, attr, sites, options in (
            (type(model.model), "forward", {"global_local_features": 2, "cuda": 2}, {
                "after_assign": {"global_local_features": '_uocr_golden_capture("assembled", global_local_features)'},
                "device_scatter": True,
            }),
            (overlay, "_block_scores_infer", {"k_bar": 1}, {
                "after_assign": {"k_bar": '_uocr_golden_capture("kbar", k_bar, idx_k)'},
            }),
            (overlay, "_infer_route_select", {"is_cand": 1, "return": 1}, {
                "after_assign": {
                    "is_cand": '_uocr_golden_capture("top16", xi, xv, is_cand, prior, x, cand)',
                },
                "before_return": '_uocr_golden_capture("top12", xi, bias, valid)',
            }),
        ):
            original = getattr(target, attr)
            namespace = inspect.unwrap(original).__globals__
            stack.callback(namespace.pop, "_uocr_golden_capture", None)
            patch(target, attr, instrument(original, trace.capture, sites, **options))
        with torch.inference_mode():
            result = model.infer(tokenizer, image_file=pages, eval_mode=True, max_length=131072,
                                 max_new_tokens=args.max_new_tokens, return_dict=True)
        grid = [tuple(pair) for pair in trace.arrays["grid"].tolist()]
        batches = trace.validate_pixels(pages, trace.arrays["image_seq_mask"], grid)
        trace.validate_language(result, tokenizer.eos_token_id)
        return trace.arrays, {
            "prompt": result["prompt"], "text": result["text"], "finish_reason": result["finish_reason"],
            "generated_tokens": len(result["token_ids"]), "logits_steps": trace.logits_count, "grid": grid,
            "vision_batches": batches, "decoder_calls": trace.forward_count,
        }


def reference_weights(model, entries, reference, torch):
    if reference == "hf_bf16":
        return
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if reference == "w4_dequant_reference" and entries[name].dtype == W4G64_DG2:
                n, k = weight.shape
                tiles = pack_w4g64_dg2(weight.float().numpy())
                scales = tiles[..., :16].copy().view("<f2").astype("float32")
                payload = tiles[..., 16:].reshape(*scales.shape[:2], 32, 8).swapaxes(-1, -2)
                nibble = torch.from_numpy(payload.copy()).to(torch.int16)
                codes = torch.stack((nibble & 15, nibble >> 4), dim=-1).flatten(-2)
                groups = ((codes ^ 8) - 8) * torch.from_numpy(scales)[..., None]
                weight.data = groups.transpose(1, 2).reshape(-1, tiles.shape[1] * 64)[:n, :k].to(torch.float16)
            else:
                weight.data = weight.to(torch.float16)


def run(args):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DASH_STAGE0"] = "head_cls"
    os.environ["TIME_DIAG"] = "0"

    import numpy as np
    import torch
    import transformers
    from PIL import __version__ as pillow_version

    if transformers.__version__ != "4.52.1":
        raise ValueError(f"official checkpoint expects transformers 4.52.1; found {transformers.__version__}")
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError("CUDA reference requires a CUDA device with BF16 support")
    args.model_dir = args.model_dir.resolve()
    weights = verified_checkpoint(args.model_dir, args.lm_head_dtype)
    package = types.ModuleType("_uocr_verified_checkpoint")
    package.__path__ = [str(args.model_dir)]
    sys.modules[package.__name__] = package
    official = importlib.import_module(f"{package.__name__}.modeling_unlimitedocr")
    overlay = importlib.import_module(f"{package.__name__}.modeling_deepseekv2")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model, loading = official.UnlimitedOCRForCausalLM.from_pretrained(
        str(args.model_dir), torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True,
        output_loading_info=True, attn_implementation="eager",
    )
    missing = {key: value for key, value in loading.items() if value}
    if missing:
        raise ValueError(f"official checkpoint loading was incomplete: {missing}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(args.model_dir), config=model.config, local_files_only=True,
    )
    if (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<PAGE>"),
            tokenizer.convert_tokens_to_ids("<image>")) != (0, 1, 128827, 128815):
        raise ValueError("official tokenizer special token IDs changed")
    reference_weights(model, weights, args.reference, torch)
    model.eval().to(args.device)
    for layer in model.model.layers:
        layer.self_attn.dash_router.use_triton = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        raise ValueError("output directory already contains a golden manifest")
    cases = []
    for name, pages in documents(args.images):
        arrays, case = export_document(model, tokenizer, official, overlay, pages, args, np, torch)
        output = args.output_dir / f"{name}.npz"
        with output.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        with output.open("rb") as stream:
            case["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        case["file"] = output.name
        case["arrays"] = {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                          for key, value in arrays.items()}
        cases.append(case)
    manifest = {
        "format_version": 1, "model": "baidu/Unlimited-OCR-2", "model_revision": REVISION,
        "reference": args.reference, "lm_head_dtype": args.lm_head_dtype if args.reference == REFERENCES[2] else None,
        "dequant_storage_dtype": "float16" if args.reference == REFERENCES[2] else None,
        "device": args.device, "pytorch": str(torch.__version__), "transformers": transformers.__version__,
        "pillow": pillow_version, "prefill_attention": "official_pytorch", "key_layers": KEY_LAYERS,
        "grid_candidates": GRID_CANDIDATES, "max_new_tokens": args.max_new_tokens,
        "logits": "raw LM head scores before the official page-count guard; step 0 follows prefill",
        "dash_ties": "compare equal-score blocks without assuming PyTorch tie ordering",
        "cases": cases,
    }
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Export golden traces from the pinned official Unlimited-OCR-2 model.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", help="ordered images or PDFs for one document")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--reference", choices=REFERENCES, default=REFERENCES[0])
    parser.add_argument("--lm-head-dtype", choices=("fp16", "w4g64"), default="fp16")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.lm_head_dtype == "w4g64" and args.reference != REFERENCES[2]:
        parser.error("--lm-head-dtype w4g64 requires --reference w4_dequant_reference")
    try:
        run(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        sys.exit(f"dump_golden: {error}")


if __name__ == "__main__":
    main()
