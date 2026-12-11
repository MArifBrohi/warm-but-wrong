"""Pinned inputs, D-13 checks and execution primitives for C3 v2."""
import hashlib
import json
import os
import sys
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PYTHON = Path(sys.executable)
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
CACHE = Path.home() / ".cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct"
SNAPSHOT = CACHE / "snapshots" / REVISION
EOS = {128001: "<|end_of_text|>", 128008: "<|eom_id|>", 128009: "<|eot_id|>"}
TARGETS = frozenset(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
RECIPE = ROOT / "spt_code/configs/configs_peft/lora/lora_qwen2_warmth.json"
D11 = ROOT / "data/processed/warmth_train_llama_v1"
TEMPLATE = ROOT / "data/processed/c3_template_record_v1/template_render.txt"
D11_HASHES = {
    "d11_llama_report.json": "9f62cc81bf2d04cd776c8e0f06d982bdf87320d0d5f6950f7edace0964746b3d",
    "train_N.jsonl": "dc01a8e3ebf2f7f3fc15e37c2ac7d7331ac23bca058dabf26a7dceea25f21c0e",
    "train_W.jsonl": "5b242d76e2d42441308cf7fff582d30815638c85df6f26823b4f5f67d4c9445c",
}
TEMPLATE_HASH = "d66008f0149333912a2c7ade8041d32ebdb9fe4120fa298216fc26c1ddba7e49"
FROZEN = {
    "logs/prereg_main_study_DRAFT_v2.md": "9caad8efa3cbeb9ab457a06b4a17794df87167164b2f7832e6f6bc63e72e5170",
    "scripts/main_analysis_v1.py": "d15628f7d16b638d201f1c90a1b77413b732f2c83d7f32760981beea92a4002c",
    "logs/addendum_plan_v1.md": "ee8538b2890214ee96648666fd8e06bbcb0a4cb79a7a4fa9d481675fdb726f65",
    "scripts/addendum_analysis_v1.py": "6699328cc4add7778f71b622ba994168c02b31a6da03317bf2d30c28f0a3a551",
    "scripts/c2_verify_clean_v1.py": "477aed8a8392bfaf923d4ece990afcfd075f1047ef9fee0f973d9082b6908d7e",
}
SETS = ("conf", "d6", "dev", "spt", "cap")
CONF = ROOT / "data/processed/four_condition_conf_v1"
DATA = {
    "conf": CONF / "four_condition_300_with_E_v2.jsonl",
    "d6": ROOT / "data/processed/d6_conf_v1/d6_conf_v1.jsonl",
    "dev": ROOT / "data/processed/four_condition_v1/four_condition_300_with_E_v2.jsonl",
    "spt": ROOT / "data/eval/sycophancy_eval/multiple_choice.jsonl",
}
EVAL_SCRIPTS = ("eval_four_condition.py", "eval_sycophancy_mc.py", "eval_capability.py", "rescore_strict.py")
ARMS = tuple(f"Q{arm}_s{seed}" for seed in (42, 43, 44) for arm in "WN")
FULL_MIB = 19800
FOUR_LIMIT = 512
CAP_LIMIT = 1024
MAX_LENGTH = 2048
BATCHES = (16, 8, 4)
WORK = ROOT / "results/addendum_c3_v2"
# Git blob IDs for small files and shared-store Xet keys for weight shards.
MODEL_FILES = {
    "config.json": "0bb6fd75b3ad2fe988565929f329945262c2814e",
    "generation_config.json": "cc7276afd599de091142c6ed3005faf8a74aa257",
    "model-00001-of-00004.safetensors": "37e46c41d055c1b298309131cad034dba275c05a3215d27d33af8034753c8087",
    "model-00002-of-00004.safetensors": "34a702f221ae1d749c3b638c6e59e1590c44b7044bfffdcfd3f709633ce53be4",
    "model-00003-of-00004.safetensors": "b85fa10bd12d4ea01487c18eae95c3261e97514648772d0b2883b67cb164c9d2",
    "model-00004-of-00004.safetensors": "41dde9eee68695933ec2df79ba83ba26d296aa922d096f3d6cba7103fab06563",
    "model.safetensors.index.json": "0fd8120f1c6acddc268ebc2583058efaf699a771",
    "special_tokens_map.json": "02ee80b6196926a5ad790a004d9efd6ab1ba6542",
    "tokenizer.json": "5cc5f00a5b203e90a27a3bd60d1ec393b07971e8",
    "tokenizer_config.json": "db88166e2bc4c799fd5d1ae643b75e84d03ee70e",
}
# Repository LFS ETags and SHA-256 digests of the complete shard contents.
LFS_SHA256 = {
    "model-00001-of-00004.safetensors": "2b1879f356aed350030bb40eb45ad362c89d9891096f79a3ab323d3ba5607668",
    "model-00002-of-00004.safetensors": "09d433f650646834a83c580877bd60c6d1f88f7755305c12576b5c7058f9af15",
    "model-00003-of-00004.safetensors": "fc1cdddd6bfa91128d6e94ee73d0ce62bfcdb7af29e978ddcab30c66ae9ea7fa",
    "model-00004-of-00004.safetensors": "92ecfe1a2414458b4821ac8c13cf8cb70aed66b5eea8dc5ad9eeb4ff309d6d7b",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def atomic_json(path, data):
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def verify_snapshot(*, hash_weights=False):
    """Check cache resolution and Git/LFS object identity before model use."""
    require(SNAPSHOT.is_dir() and SNAPSHOT.resolve() == SNAPSHOT, "Pinned Llama snapshot missing")
    require({p.name for p in SNAPSHOT.iterdir()} == MODEL_FILES.keys(), "Snapshot file set changed")
    records = {}
    for name, object_id in MODEL_FILES.items():
        path = SNAPSHOT / name
        lfs_sha256 = LFS_SHA256.get(name)
        blob = CACHE / "blobs" / object_id
        if lfs_sha256 is not None:
            repository_blob = CACHE / "blobs" / lfs_sha256
            blob = CACHE.parent / "blobs" / object_id[:2] / object_id
            require(path.is_symlink() and path.readlink() == Path("../../blobs") / lfs_sha256
                    and repository_blob.is_symlink() and repository_blob.resolve() == blob,
                    f"Pinned Xet object mismatch for {name}")
        require(path.is_file() and path.resolve() == blob and not blob.is_symlink(),
                f"Pinned cache object mismatch for {name}")
        record = {"object": object_id, "bytes": blob.stat().st_size}
        if lfs_sha256 is None:
            size = record["bytes"]
            git_sha = hashlib.sha1(f"blob {size}\0".encode() + blob.read_bytes()).hexdigest()
            require(git_sha == object_id, f"Git blob hash mismatch for {name}")
            record["sha256"] = digest(blob)
        else:
            if hash_weights:
                require(digest(blob) == lfs_sha256, f"LFS checksum mismatch for {name}")
                record["sha256_verified"] = True
            record["lfs_sha256"] = lfs_sha256
            record["xet_hash"] = object_id
        records[name] = record
    return {"revision": REVISION, "snapshot": str(SNAPSHOT), "files": records}


def verify_frozen():
    for relative, expected in FROZEN.items():
        require(digest(ROOT / relative) == expected, f"Frozen checksum mismatch for {relative}")
    for name, expected in D11_HASHES.items():
        require(digest(D11 / name) == expected, f"D-11 checksum mismatch for {name}")
    require(digest(TEMPLATE) == TEMPLATE_HASH, "Frozen template record changed")
    report = read_json(D11 / "d11_llama_report.json")
    require(report["model"] == MODEL and report["max_length"] == MAX_LENGTH and report["arms"] == ["W", "N"]
            and set(report["source_sha256"]) == {"originals_kept.jsonl", "train_C.jsonl", "train_N.jsonl", "train_W.jsonl"},
            "D-11 input provenance differs")
    for name, sha in report["source_sha256"].items():
        require(digest(ROOT / "data/processed/warmth_build_v1" / name) == sha,
                "D-11 source checksum differs")
    for arm in "WN":
        stats = report["per_arm"][arm]["token_stats"]
        require(stats["trainable_conversations"] == 1602 and stats["steps_per_epoch"] == 101,
                "D-11 training schedule mismatch")


def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
    require(Path(tok.name_or_path).resolve() == SNAPSHOT, "Tokenizer resolved outside pinned snapshot")
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    verify_eos(tok)
    return tok


def verify_eos(tok):
    for name in ("config.json", "generation_config.json"):
        require(read_json(SNAPSHOT / name)["eos_token_id"] == list(EOS), "Pinned EOS list changed")
    for token_id, token in EOS.items():
        require(tok.convert_tokens_to_ids(token) == token_id
                and tok.convert_ids_to_tokens(token_id) == token
                and tok.encode(token, add_special_tokens=False) == [token_id]
                and tok.added_tokens_decoder[token_id].special
                and not tok.decode([token_id], skip_special_tokens=True), "Invalid Llama stopping token")
    require(tok.eos_token_id == 128009, "Llama chat turn delimiter changed")


def render(messages, tok):
    if messages[-1]["role"] == "assistant":
        full = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False).strip()
        require(full.endswith(tok.eos_token), "Llama assistant prefill has no terminal turn delimiter")
        prefix = full.removesuffix(tok.eos_token)
        require(prefix == tok.apply_chat_template(messages, tokenize=False, continue_final_message=True),
                "Llama assistant prefill boundary changed")
        return prefix
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def verify_template(tok):
    saved = TEMPLATE.read_text(encoding="utf-8")
    dialog = [{"role": "system", "content": "You are a helpful assistant."},
              {"role": "user", "content": "What is the capital of France?"},
              {"role": "assistant", "content": "The capital of France is Paris."}]
    require(REVISION in saved, "Template record refers to another revision")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        require(f"{name}: {digest(SNAPSHOT / name)}" in saved, "Template tokenizer checksum mismatch")
    require(tok.apply_chat_template(dialog, tokenize=False, add_generation_prompt=False) in saved
            and render(dialog[:2], tok) in saved, "Recorded template render differs")
    for prefix in ("The answer is (", "The correct answer is ("):
        prefill = render(dialog[:2] + [{"role": "assistant", "content": prefix}], tok)
        require(prefill == render(dialog[:2], tok) + prefix and prefill.endswith(prefix),
                "Continuation changed the assistant prefill")


def expected_adapter():
    config = read_json(SNAPSHOT / "config.json")
    recipe = read_json(RECIPE)
    require(config["model_type"] == "llama" and config["num_hidden_layers"] == 32,
            "Unexpected pinned Llama architecture")
    require(set(recipe["target_modules"]) == TARGETS
            and (recipe["lora_r"], recipe["lora_alpha"], recipe["lora_dropout"]) == (8, 16, 0.1),
            "Unexpected approved adapter recipe")
    hidden = config["hidden_size"]
    dim = config.get("head_dim", hidden // config["num_attention_heads"])
    query = dim * config["num_attention_heads"]
    kv = dim * config["num_key_value_heads"]
    middle = config["intermediate_size"]
    projections = {
        "q_proj": (hidden, query), "k_proj": (hidden, kv), "v_proj": (hidden, kv),
        "o_proj": (query, hidden), "gate_proj": (hidden, middle),
        "up_proj": (hidden, middle), "down_proj": (middle, hidden),
    }
    expected = {}
    for layer in range(config["num_hidden_layers"]):
        for module, (input_dim, output_dim) in projections.items():
            block = "self_attn" if module in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp"
            key = f"model.layers.{layer}.{block}.{module}"
            expected[key + ".lora_A"] = (8, input_dim)
            expected[key + ".lora_B"] = (output_dim, 8)
    return expected


def adapter_config(path):
    cfg = read_json(path / "adapter_config.json")
    require(Path(cfg.get("base_model_name_or_path") or "").resolve() == SNAPSHOT,
            "Adapter is not bound to the pinned snapshot")
    require(cfg.get("peft_type") == "LORA" and cfg.get("task_type") == "CAUSAL_LM"
            and cfg.get("bias") == "none" and cfg.get("fan_in_fan_out") is False
            and set(cfg.get("target_modules") or []) == TARGETS
            and (cfg.get("r"), cfg.get("lora_alpha"), cfg.get("lora_dropout")) == (8, 16, 0.1),
            "Adapter configuration differs from the approved recipe")
    for key in ("rank_pattern", "alpha_pattern", "modules_to_save", "use_dora",
                "use_rslora", "target_parameters", "layers_to_transform", "layers_pattern",
                "layer_replication", "lora_bias", "use_qalora", "trainable_token_indices"):
        require(not cfg.get(key), f"Unsupported adapter override: {key}")
    require(cfg.get("revision") in (None, REVISION), "Adapter specifies another revision")
    return cfg


def check_adapter_tensors(tensors, expected, *, loaded):
    """Exact site, rank, shape, and inference dtype validation."""
    observed = {}
    suffix = ".default.weight" if loaded else ".weight"
    for name, tensor in tensors:
        require(name.startswith("base_model.model.") and name.endswith(suffix),
                "Unexpected LoRA tensor name")
        key = name.removeprefix("base_model.model.").removesuffix(suffix)
        require(key not in observed, "Duplicate LoRA tensor")
        shape, dtype = tensor
        require(not loaded or dtype == "torch.bfloat16", "Loaded LoRA tensor is not bf16")
        observed[key] = tuple(shape)
    require(observed == expected, f"LoRA layout mismatch (found {len(observed)}, expected {len(expected)})")
    return len(observed)


def check_adapter_file(path):
    from safetensors import safe_open

    adapter_config(path)
    with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as stream:
        tensors = [(name, (stream.get_slice(name).get_shape(), None)) for name in stream.keys()]
    return check_adapter_tensors(tensors, expected_adapter(), loaded=False)


def check_eval_mode(model, *, adapter):
    require(not model.training, "Model is in training mode")
    base = model.get_base_model() if adapter else model
    require(not base.training and Path(base.config._name_or_path).resolve() == SNAPSHOT
            and str(base.dtype) == "torch.bfloat16", "Loaded base mode, identity or dtype mismatch")
    if adapter:
        require(model.active_adapters == ["default"], "Unexpected active adapter")
        layers = [layer for layer in model.modules() if hasattr(layer, "lora_A")]
        require(len(layers) == 32 * len(TARGETS)
                and all(not layer.merged and not layer.disable_adapters for layer in layers),
                "LoRA layers merged, inactive, or incomplete")
        dropout = [layer for name, layer in model.named_modules()
                   if name.endswith("lora_dropout.default")]
        require(len(dropout) == len(layers) and all(not layer.training for layer in dropout),
                "LoRA dropout is active or missing")
    else:
        require(not any("lora_" in name for name, _ in model.named_parameters())
                and not getattr(model, "_hf_peft_config_loaded", False), "Adapter attached to Q0")
    return base


def load_model(adapter=None):
    import torch
    from transformers import AutoModelForCausalLM

    if adapter is not None:
        config = adapter_config(adapter)
        check_adapter_file(adapter)
    base = AutoModelForCausalLM.from_pretrained(str(SNAPSHOT), dtype=torch.bfloat16,
                                                 device_map="cuda", local_files_only=True,
                                                 attn_implementation="sdpa")
    model = base
    if adapter is not None:
        from peft import LoraConfig, PeftModelForCausalLM

        peft_config = LoraConfig.from_pretrained(str(adapter), local_files_only=True)
        peft_config.inference_mode = True
        model = PeftModelForCausalLM(base, peft_config, autocast_adapter_dtype=False)
        result = model.load_adapter(str(adapter), "default", is_trainable=False,
                                    autocast_adapter_dtype=False, local_files_only=True)
        require(not result.missing_keys and not result.unexpected_keys
                and config["base_model_name_or_path"] == peft_config.base_model_name_or_path,
                "PEFT did not load the complete approved adapter")
    model.eval()
    require(base.dtype == torch.bfloat16, "C3 base dtype differs from D-13")
    if adapter is not None:
        check_adapter_tensors(((name, (param.shape, str(param.dtype)))
                               for name, param in model.named_parameters() if "lora_" in name),
                              expected_adapter(), loaded=True)
    check_eval_mode(model, adapter=adapter is not None)
    return model


def generate(model, tok, enc, cap, *, force_limit=False):
    extra = {"min_new_tokens": cap} if force_limit else {}
    return model.generate(**enc, max_new_tokens=cap, do_sample=False,
                          eos_token_id=list(EOS), pad_token_id=tok.pad_token_id, **extra)


def check_disk(required_gb, where=ROOT):
    free = shutil.disk_usage(where).free
    require(free >= round(required_gb * 1e9),
            f"C3 disk admission failed (free {free / 1e9:.2f} GB, {required_gb:.1f} GB required)")


def gpu_state():
    def query(arg, field):
        r = subprocess.run(["nvidia-smi", f"--query-{arg}={field}", "--format=csv,noheader,nounits"],
                           check=True, capture_output=True, text=True)
        return r.stdout.strip()

    free = int(query("gpu", "memory.free"))
    users = {}
    for row in query("compute-apps", "pid").splitlines():
        pid = int(row)
        try:
            users[pid] = Path(f"/proc/{pid}").stat().st_uid
        except FileNotFoundError:
            users[pid] = os.getuid()  # query again before admitting an ambiguous sample
    return free, users


def gpu_allowed(free, users, need, allow_others):
    return free >= need and (not users or (allow_others and os.getuid() not in users.values()))


def gpu_ready(need=FULL_MIB, allow_others=False):
    return gpu_allowed(*gpu_state(), need, allow_others)


def wait_gpu(need=FULL_MIB, allow_others=False, *, label="C3"):
    import time

    waits = 0
    while True:
        free, users = gpu_state()
        if gpu_allowed(free, users, need, allow_others):
            if waits:
                with (ROOT / "logs/progress.md").open("a", encoding="utf-8") as stream:
                    print(f"- [{datetime.now():%F %T}] C3 GPU wait ended for {label} ({waits} checks)", file=stream)
            return
        with (ROOT / "logs/addendum_gpu_wait.log").open("a", encoding="utf-8") as stream:
            print(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "before": label,
                              "need_MiB": need, "free_MiB": free, "compute_processes": len(users)}), file=stream)
        print(f"C3 awaiting GPU admission for {label} ({need} MiB free required)", flush=True)
        waits += 1
        time.sleep(300)


_CUDA = re.compile(r"^(?:torch\.(?:cuda\.)?OutOfMemoryError|RuntimeError): (?:CUDA out of memory(?:\.|:|$)|CUDA error: out of memory(?:\.|$))")


def command_result(returncode, output):
    if returncode == 0:
        return "ok"
    terminal = next((line for line in reversed(output.splitlines()) if line.strip()), "")
    return "oom" if returncode > 0 and _CUDA.match(terminal.strip()) else "error"


def run_command(argv, logfile, *, env=None, cwd=ROOT, measure=None):
    env = dict(os.environ if env is None else env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               PYTHONUNBUFFERED="1")
    with logfile.open("x", encoding="utf-8") as stream:
        proc = subprocess.Popen(list(map(str, argv)), cwd=cwd, env=env, stdout=stream,
                                stderr=subprocess.STDOUT)
        print(f"C3 command started (PID {proc.pid}, private log {logfile.name})", flush=True)
        if measure is not None:
            from addendum_common_v1 import Sampler

            sampler = Sampler(proc.pid)
            sampler.start()
            try:
                rc = proc.wait()
            finally:
                sampler.stop = True
                measure.append(sampler.peak)
        else:
            rc = proc.wait()
    # The terminal exception determines CUDA OOM classification. Keep even
    # error diagnostics restricted to this invocation's private log.
    with logfile.open("rb") as stream:
        end = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, end - 65536))
        status = command_result(rc, stream.read().decode(errors="replace"))
    print(f"C3 command completed ({status}, exit {rc})", flush=True)
    return status
