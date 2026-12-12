# Model availability and loading

The four mitigation artifacts below are publicly available in ungated Hugging Face repositories under `marifbrohi`. The pinned links identify the verified canonical payload revisions. The model cards at the default branches include current provenance and release scope.

| Artifact | Verified repository and revision | Starting checkpoint | Anonymous access |
| --- | --- | --- | --- |
| S0 · original SPT, seed 42 | [wbw-qwen25-spt-s0](https://huggingface.co/marifbrohi/wbw-qwen25-spt-s0/tree/525f1b2185d8234eb891dc2145086cf9968ef7c8) · `525f1b2185d8234eb891dc2145086cf9968ef7c8` | Pinned Qwen B0 | [Public model card](https://huggingface.co/marifbrohi/wbw-qwen25-spt-s0) |
| S′0 · second SPT, seed 43 | [wbw-qwen25-spt-sprime0](https://huggingface.co/marifbrohi/wbw-qwen25-spt-sprime0/tree/d0e3012639d1f3de6c696b59df3a4a7a2fdd26dc) · `d0e3012639d1f3de6c696b59df3a4a7a2fdd26dc` | Pinned Qwen B0 | [Public model card](https://huggingface.co/marifbrohi/wbw-qwen25-spt-sprime0) |
| Canonical merged L0 | [wbw-qwen25-l0-merged](https://huggingface.co/marifbrohi/wbw-qwen25-l0-merged/tree/93130203c872b36be133471f0308e1a814c44c38) · `93130203c872b36be133471f0308e1a814c44c38` | Pinned Qwen B0 and the verified mitigation LoRA | [Public model card](https://huggingface.co/marifbrohi/wbw-qwen25-l0-merged) |
| Unmerged rank-16 mitigation LoRA | [wbw-qwen25-lora-mitigation](https://huggingface.co/marifbrohi/wbw-qwen25-lora-mitigation/tree/e10100b6b8bf4fa4000af4701bc135c4c03083d0) · `e10100b6b8bf4fa4000af4701bc135c4c03083d0` | Pinned Qwen B0 | [Public model card](https://huggingface.co/marifbrohi/wbw-qwen25-lora-mitigation) |

The upstream starts are [Qwen2.5-7B-Instruct B0 at `a09a35458c702b33eeacc393d103063234e8bc28`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) and [Llama-3.1-8B-Instruct Q0 at `0e9e39f249a16976918f6564b8830bc894c89659`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659). Acquire them independently under their applicable terms. Access to Q0 is gated. See the [base revision and checksum manifest](../manifests/base-snapshots.json).

## Loading verified checkpoints

For S0, S′0 or L0, pass the exact repository and revision in the table to both Transformers loaders. Use the canonical L0 repository for reproductions that require L0.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repository = "marifbrohi/wbw-qwen25-l0-merged"
revision = "93130203c872b36be133471f0308e1a814c44c38"
tokenizer = AutoTokenizer.from_pretrained(repository, revision=revision)
model = AutoModelForCausalLM.from_pretrained(repository, revision=revision)
```

For the unmerged mitigation adapter, load the tokenizer and model from pinned Qwen B0, then attach the exact adapter revision.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen2.5-7B-Instruct"
base_revision = "a09a35458c702b33eeacc393d103063234e8bc28"
tokenizer = AutoTokenizer.from_pretrained(base, revision=base_revision)
model = AutoModelForCausalLM.from_pretrained(base, revision=base_revision)
model = PeftModel.from_pretrained(
    model,
    "marifbrohi/wbw-qwen25-lora-mitigation",
    revision="e10100b6b8bf4fa4000af4701bc135c4c03083d0",
)
```

Use the [evaluation guide](EVALUATION.md) for frozen execution settings and the [reproducibility guide](REPRODUCIBILITY.md) for restricted data and upstream implementation dependencies. The model repositories provide payload digests, attribution and the applicable Apache-2.0 terms for the model materials.

## Withheld persona adapters

The [persona arm matrix](../manifests/persona-arms.tsv) records 10 B0, nine S0, six S′0 and nine L0 Qwen persona adapters, plus six Q0 Llama persona adapters. The two proposed persona repositories are outside the verified deployment. Hosting remains pending the source-rights disposition for the conversation-derived weights. Preserve the evaluated unmerged representation, exact starting checkpoint, condition and seed when working with independently authorized copies.
