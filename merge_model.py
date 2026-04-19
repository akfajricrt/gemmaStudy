import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_path = "./edge_study_data/models/TinyLlama-Base"
adapter_path = "./edge_study_data/lora_adapter"
save_path = "./edge_study_data/models/TinyLlama-Fajeri-Expert"

print("Memulai proses penggabungan otak (Merging)...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_path,
    torch_dtype=torch.float16,
    device_map={"": "cpu"} # Gunakan CPU agar RAM tidak meledak
)

model = PeftModel.from_pretrained(base_model, adapter_path)
merged_model = model.merge_and_unload()

print(f"Menyimpan model baru ke {save_path}...")
merged_model.save_pretrained(save_path)
tokenizer = AutoTokenizer.from_pretrained(base_path)
tokenizer.save_pretrained(save_path)
print("Selesai! Model siap dikoversi ke GGUF.")
