#!/usr/bin/env python3
"""fal flashpack vs safetensors on the Wan 2.1 I2V 14B 720P components (diffusers path).

convert: load each component with diffusers/transformers at its serving dtype,
         save (a) a flashpack pack and (b) a plain safetensors copy at the same
         dtype (control: isolates the reader from the fp32->bf16 size halving).
load:    one component, one format, one process; prints load seconds to cuda.
         Formats: orig (the hub checkpoint, DiT/T5 fp32 on disk), st (re-saved
         safetensors at serving dtype), fp (flashpack).

usage: flashpack_bench.py convert
       flashpack_bench.py load COMPONENT FORMAT
"""
import os
import sys
import time

T_START = time.perf_counter()

import torch  # noqa: E402
from diffusers.models import AutoencoderKLWan, WanTransformer3DModel  # noqa: E402
from flashpack.integrations.diffusers import FlashPackDiffusersModelMixin  # noqa: E402
from flashpack.integrations.transformers import FlashPackTransformersModelMixin  # noqa: E402
from transformers import CLIPVisionModel, UMT5EncoderModel  # noqa: E402

T_IMPORT = time.perf_counter() - T_START

SRC = "/workspace/wan_i2v_720p"
OUT = "/workspace/flashpack_out"


class FPWanTransformer(WanTransformer3DModel, FlashPackDiffusersModelMixin):
    flashpack_ignore_prefixes = ["rope"]


class FPWanVAE(AutoencoderKLWan, FlashPackDiffusersModelMixin):
    pass


class FPUMT5(UMT5EncoderModel, FlashPackTransformersModelMixin):
    flashpack_ignore_names = ["encoder.embed_tokens.weight"]


class FPCLIPVision(CLIPVisionModel, FlashPackTransformersModelMixin):
    pass


# component -> (class, serving dtype) ; dtypes follow SGLang's Wan I2V defaults
COMPONENTS = {
    "transformer": (FPWanTransformer, torch.bfloat16),
    "text_encoder": (FPUMT5, torch.bfloat16),
    "image_encoder": (FPCLIPVision, torch.bfloat16),
    "vae": (FPWanVAE, torch.float32),
}


def convert():
    for name, (cls, dtype) in COMPONENTS.items():
        if os.path.exists(os.path.join(OUT, "st", name, "config.json")):
            continue
        t = time.perf_counter()
        m = cls.from_pretrained(os.path.join(SRC, name), torch_dtype=dtype).to(dtype)
        t_load = time.perf_counter() - t
        t = time.perf_counter()
        os.makedirs(os.path.join(OUT, "fp", name), exist_ok=True)
        m.save_pretrained_flashpack(os.path.join(OUT, "fp", name))
        t_fp = time.perf_counter() - t
        t = time.perf_counter()
        m.save_pretrained(os.path.join(OUT, "st", name), safe_serialization=True,
                          max_shard_size="5GB")
        t_st = time.perf_counter() - t
        print(f"convert {name}: load {t_load:.1f}s flashpack-save {t_fp:.1f}s "
              f"st-save {t_st:.1f}s", flush=True)
        del m


def load(name, fmt):
    cls, dtype = COMPONENTS[name]
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    t = time.perf_counter()
    if fmt == "fp":
        m = cls.from_pretrained_flashpack(os.path.join(OUT, "fp", name), device="cuda")
    else:
        path = os.path.join(SRC, name) if fmt == "orig" else os.path.join(OUT, "st", name)
        m = cls.from_pretrained(path, torch_dtype=dtype, device_map="cuda")
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    nbytes = sum(p.numel() * p.element_size() for p in m.parameters())
    dts = {p.dtype for p in m.parameters()}
    print(f"RESULT component={name} fmt={fmt} load_s={dt:.2f} import_s={T_IMPORT:.2f} "
          f"param_GB={nbytes/1e9:.2f} dtypes={sorted(str(d) for d in dts)}", flush=True)
    return m


if __name__ == "__main__":
    if sys.argv[1] == "convert":
        convert()
    else:
        load(sys.argv[2], sys.argv[3])
