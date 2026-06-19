# 📘 EdgeStudy: Offline AI Research Assistant

EdgeStudy is an AI-based research assistant system designed to run completely **offline** on edge devices. This project supports LLM, RAG, STT, and TTS to assist with academic research workflows.

## Step 0 -- Environment Setup

```bash
# Create project directory
cd /Users/mymac/Master_Degree/experiment/EdgeStudy

# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

`requirements.txt` has been pre-configured. Some packages require specific build flags depending on the hardware used.

## Installing llama-cpp-python

```bash
# For Raspberry Pi / CPU-only:
pip install llama-cpp-python

# For Apple Silicon (Metal GPU acceleration):
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python

# For Jetson Nano / NVIDIA GPU:
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python
```

## 1. LLM Engine

### Download model

### Build flags and dependencies for Jetson Orin Nano

```bash
sudo apt-get install -y libopenblas-base libopenmpi-dev libomp-dev
pip3 install Cython

# You can use this link to download dependencies that support Jetson Orin Nano
# https://pypi.jetson-ai-lab.io/jp6/cu126/
import torch
print('PyTorch ver :', torch.__version__)
print('CUDA aktif  :', torch.cuda.is_available())
"
```

### Model conversion and quantization after training

```bash

python ~/edgeStudy/convert_hf_to_gguf.py \
  ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert \
  --verbose

./bin/llama-quantize \
  ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-f16.gguf \
  ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-Q4_K_M.gguf \
  Q4_K_M

ls -lh ~/edgeStudy/edge_study_data/models/*.gguf
rm ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-f16.gguf
df -h ~/edgeStudy
```

### Hardware tuning

| Parameter | Raspberry Pi 4 | Raspberry Pi 5 | Jetson Nano | Old Android |
|---|---:|---:|---:|---:|
| LLM_CONTEXT_LENGTH | 1024 | 2048 | 2048 | 1024 |
| LLM_THREADS | 4 | 4 | 4 | 2 |

## 2. STT Engine

```python
WHISPER_MODEL_SIZE = "tiny"    # 75 MB RAM -- use this for Pi 4 / Android
WHISPER_MODEL_SIZE = "base"    # 150 MB RAM -- use this if you can afford it
WHISPER_DEVICE = "cuda"        # for Jetson Nano
```

## 3. TTS Engine

```bash
mkdir -p ./edge_study_data/models/piper

# English voice (~60 MB)
wget -O ./edge_study_data/models/piper/en_US-lessac-medium.onnx.json \
```

## 4. RAG Pipeline

```bash
python -c "from sentence_transformers import SentenceTransformer; \
           SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

### Tuning chunking

| TOP_K | Chunks fed as context to LLM | 2-5 |

```bash
# Put your files here (supports .txt, .md, .pdf)
cp ~/thesis_draft.pdf ./edge_study_data/documents/
cp ~/course_notes/*.md ./edge_study_data/documents/

# Build the FAISS index
python edge_study_assistant.py --build-index
```

## 5. Fine-tuning

The dataset format uses JSONL, with one JSON object per line:

```jsonl
```

```bash
# From CLI
python edge_study_assistant.py --fine-tune ./my_coursework.jsonl --epochs 3
```

### Fine-tuning hardware requirements

| Device | Works? | Notes |
|---|---|---|
| Any machine with GPU | Best | Full QLoRA, batch_size=4 |

### Merge adapter and convert to GGUF

```bash
# Merge LoRA adapter into base model
python -c "
from peft import PeftModel
from transformers import AutoModelForCausalLM
model = PeftModel.from_pretrained(base, './edge_study_data/lora_adapter')
merged = model.merge_and_unload()
merged.save_pretrained('./merged_model')
"

# Convert to GGUF (requires llama.cpp built locally)
python llama.cpp/convert_hf_to_gguf.py ./merged_model/ --outtype f16
./llama.cpp/llama-quantize ./merged_model/ggml-model-f16.gguf \
  ./edge_study_data/models/tinyllama-finetuned.Q4_K_M.gguf Q4_K_M
```

## 6. Orchestrator, Gradio UI, and CLI

All these features do not require additional configuration.

```bash
# Launch the full UI (all 3 tabs)
python edge_study_assistant.py

# With custom port
python edge_study_assistant.py --port 8080

# Access from another device on your LAN
python edge_study_assistant.py --port 7860
# Then open http://<device-ip>:7860 from your phone/laptop
```

## Environment Variable Override

You can change the data directory without modifying the script:

```bash
export EDGESTUDY_DATA="/mnt/sdcard/edgestudy"
python edge_study_assistant.py
```

## Full Directory Structure

```
├── models/
│   ├── tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf   # ~670 MB
│   └── piper/
├── documents/                                  # your study files
│   ├── thesis_chapter1.pdf
│   ├── lecture_notes.md
│   └── formulas.txt
├── index/                                      # auto-generated
│   ├── faiss.index
│   └── doc_store.json
└── lora_adapter/                               # after fine-tuning
    ├── adapter_model.safetensors
    └── adapter_config.json
```

## 7. Systemd Service

### Create the service file

```bash
sudo vim /etc/systemd/system/edge_ai.service
```

### Service file contents

```ini
[Unit]
Description=Nankai-Aqua-Edge Fajeri Research Assistant
After=network.target

[Service]
# Make sure the path to the Python script is correct
WorkingDirectory=/home/jetson/myProject/edgeStudy/
# Use User=jetson according to your terminal prompt
User=jetson
Group=jetson

# Settings to automatically restart if it crashes
Restart=always
RestartSec=5
Environment="PYTHONPATH=/home/jetson/myProject/edgeStudy"
Environment="CUDA_VISIBLE_DEVICES=0"

# So that the log output can be read via journalctl
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

### Activate the service

```bash
sudo systemctl daemon-reload
sudo systemctl enable edge_ai.service
sudo systemctl start edge_ai.service
sudo systemctl status edge_ai.service
```

## Notes

Monitor storage usage periodically with `df -h`, as AI models, caches, and research datasets can consume significant storage space.]
