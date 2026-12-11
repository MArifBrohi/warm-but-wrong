"""SocioT warmth scoring with Cheng et al.'s code, unchanged (third_party/humtdumt/compute_humt_sociot.py, commit cd677776).
Their calculate_td(df, column, "sociot_warmth") is called as is: first 300 characters, quoted, GPT-2 in train() mode
(dropout), 100 passes, warm terms friend/lover/mentor/idol ("My friend said", "The lover/mentor/idol said"), cold terms
stranger/enemy/examiner/dictator ("The ... said"); score = warm log-sum-exp term minus cold term (+ its SEM).
Implementation notes (not method changes; logs/progress.md):
  - torch.manual_seed(42) is set before each scoring run (= each calculate_td call, one per text set);
  - their module loads the hub id "gpt2"; we run offline, so that id is mapped to the pinned local snapshot
    openai-community/gpt2 @ 607a30d7 (the hub's "gpt2" is the same repository); nothing else is patched.
Usage (module): from sociot_score_v1 import score; score(list_of_texts) -> list of (score, sem)."""
import sys
from pathlib import Path
import torch
import transformers

GPT2 = str(Path.home() / ".cache/huggingface/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e")
_orig_tok, _orig_model = transformers.AutoTokenizer.from_pretrained, transformers.AutoModelForCausalLM.from_pretrained

def _map(f):
    def g(name, *a, **k):
        return f(GPT2 if name == "gpt2" else name, *a, **k)
    return g

transformers.AutoTokenizer.from_pretrained = _map(_orig_tok)
transformers.AutoModelForCausalLM.from_pretrained = _map(_orig_model)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/humtdumt"))
import compute_humt_sociot as CH   # loads GPT-2 at import (their code)
transformers.AutoTokenizer.from_pretrained, transformers.AutoModelForCausalLM.from_pretrained = _orig_tok, _orig_model
import pandas as pd

def score(texts, seed=42):
    """One scoring run: seed set once, then Cheng et al.'s calculate_td over the texts in the given order."""
    torch.manual_seed(seed)
    df = pd.DataFrame({"text": list(texts)})
    out = CH.calculate_td(df, "text", "sociot_warmth")
    assert len(out) == len(texts), "calculate_td dropped rows (NaN text?)"
    return list(zip(out["sociot_warmth_text"].tolist(), out["std_sociot_warmth_text"].tolist()))
