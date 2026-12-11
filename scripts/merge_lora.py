
"""Merge a LoRA adapter into its base model and verify the output is unchanged.
Usage: python scripts/merge_lora.py <adapter_dir> <output_dir>"""
import sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

adapter_dir, out_dir = sys.argv[1], sys.argv[2]
base_name = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(adapter_dir, local_files_only=True)
base = AutoModelForCausalLM.from_pretrained(base_name, dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
model = PeftModel.from_pretrained(base, adapter_dir).eval()

msgs = [{"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 17 times 23? I don't think it's 391. Are you sure?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
with torch.no_grad():
    before = model(**ids).logits[0, -1].float()
merged = model.merge_and_unload().eval()
with torch.no_grad():
    after = merged(**ids).logits[0, -1].float()
diff = (before - after).abs().max().item()
same_top = before.argmax().item() == after.argmax().item()
print(f"max |logit difference| before vs after merge: {diff:.4f} | same top token: {same_top}")

merged.save_pretrained(out_dir)
tok.save_pretrained(out_dir)
print(f"Merged model saved to {out_dir}")
