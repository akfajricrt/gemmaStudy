# 📘 EdgeStudy: Offline AI Research Assistant

EdgeStudy adalah sistem asisten riset berbasis AI yang dirancang untuk berjalan sepenuhnya secara **luring (offline)** pada perangkat edge. Proyek ini mendukung LLM, RAG, STT, dan TTS untuk membantu alur riset akademik.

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

`requirements.txt` sudah dikonfigurasi sebelumnya. Beberapa paket membutuhkan build flags khusus tergantung hardware yang digunakan.

## Instalasi llama-cpp-python

```bash
# For Raspberry Pi / CPU-only:
pip install llama-cpp-python

# For Apple Silicon (Metal GPU acceleration):
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python

# For Jetson Nano / NVIDIA GPU:
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python
```

## 1. LLM Engine

### Unduh model

```bash
mkdir -p ./edge_study_data/models

# Option A: TinyLlama 1.1B (recommended for <= 2GB RAM, ~670 MB)
huggingface-cli download TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF \
  tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  --local-dir ./edge_study_data/models

# Option B: Phi-2 2.7B (better quality, needs ~1.6 GB RAM)
huggingface-cli download TheBloke/phi-2-GGUF \
  phi-2.Q4_K_M.gguf \
  --local-dir ./edge_study_data/models
```

### Build flags dan dependensi Jetson Orin Nano

```bash
# Download langsung wheel dari NVIDIA
sudo apt-get update
sudo apt-get install -y libopenblas-base libopenmpi-dev libomp-dev
pip3 install Cython

# Bisa gunakan link ini untuk download dependensi yang support Jetson Orin Nano
# https://pypi.jetson-ai-lab.io/jp6/cu126/
# https://pypi.jetson-ai-lab.io/jp6/cu126/llama_cpp_python-0.3.14-cp310-cp310-linux_aarch64.whl

pip3 install --no-cache-dir --extra-index-url https://pypi.nvidia.com torch==2.3.0
pip3 install --no-cache-dir --extra-index-url https://pypi.nvidia.com torchvision==0.18.0

python3 -c "
import torch
print('PyTorch ver :', torch.__version__)
print('CUDA aktif  :', torch.cuda.is_available())
print('GPU name    :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
"
```

### Konversi dan kuantisasi model setelah training

```bash
# Setelah dataset sudah dilatih, jalankan ini untuk mengamankan model
python3 merge_model.py

python ~/edgeStudy/convert_hf_to_gguf.py \
  ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert \
  --outtype f16 \
  --outfile ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-f16.gguf \
  --verbose

./bin/llama-quantize \
  ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-f16.gguf \
  ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-Q4_K_M.gguf \
  Q4_K_M

ls -lh ~/edgeStudy/edge_study_data/models/*.gguf
rm ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-f16.gguf
df -h ~/edgeStudy
```

### Tuning hardware

| Parameter | Raspberry Pi 4 | Raspberry Pi 5 | Jetson Nano | Old Android |
|---|---:|---:|---:|---:|
| LLM_GGUF_PATH | TinyLlama Q4_K_M | TinyLlama Q4_K_M | Phi-2 Q4_K_M | TinyLlama Q4_K_M |
| LLM_CONTEXT_LENGTH | 1024 | 2048 | 2048 | 1024 |
| LLM_THREADS | 4 | 4 | 4 | 2 |
| LLM_GPU_LAYERS | 0 | 0 | 20 (CUDA) | 0 |

## 2. STT Engine

`faster-whisper` akan mengunduh model otomatis saat pertama digunakan.

```python
WHISPER_MODEL_SIZE = "tiny"    # 75 MB RAM -- use this for Pi 4 / Android
WHISPER_MODEL_SIZE = "base"    # 150 MB RAM -- use this if you can afford it

WHISPER_DEVICE = "cpu"         # for Pi / Android
WHISPER_DEVICE = "cuda"        # for Jetson Nano

WHISPER_COMPUTE = "int8"       # CPU edge devices (fastest, lowest RAM)
WHISPER_COMPUTE = "float16"    # Jetson Nano with CUDA
```

## 3. TTS Engine

```bash
mkdir -p ./edge_study_data/models/piper

# English voice (~60 MB)
wget -O ./edge_study_data/models/piper/en_US-lessac-medium.onnx \
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx"

wget -O ./edge_study_data/models/piper/en_US-lessac-medium.onnx.json \
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"

# For Chinese TTS, download a Chinese voice instead:
wget -O ./edge_study_data/models/piper/zh_CN-huayan-medium.onnx \
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx"
```

TTS bersifat opsional. Jika file model tidak ada, fitur ini akan dinonaktifkan secara otomatis dan mengembalikan `None`.

## 4. RAG Pipeline

Embedding model akan diunduh otomatis, tetapi untuk setup offline penuh, pre-cache model berikut:

```bash
python -c "from sentence_transformers import SentenceTransformer; \
           SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

### Tuning chunking

| Parameter | Effect | Recommended |
|---|---|---|
| CHUNK_SIZE | Characters per chunk | 300-800 |
| CHUNK_OVERLAP | Overlap avoids splitting key sentences | 10-20% of CHUNK_SIZE |
| TOP_K | Chunks fed as context to LLM | 2-5 |

### Tambahkan dokumen dan bangun index

```bash
# Put your files here (supports .txt, .md, .pdf)
cp ~/thesis_draft.pdf ./edge_study_data/documents/
cp ~/course_notes/*.md ./edge_study_data/documents/

# Build the FAISS index
python edge_study_assistant.py --build-index
```

## 5. Fine-tuning

Format dataset gunakan JSONL, satu objek JSON per baris:

```jsonl
{"instruction": "Explain gradient descent", "input": "", "output": "Gradient descent is an optimization algorithm..."}
{"instruction": "Summarize this paragraph", "input": "Deep learning uses...", "output": "The paragraph describes..."}
```

### Jalankan fine-tuning

```bash
# From CLI
python edge_study_assistant.py --fine-tune ./my_coursework.jsonl --epochs 3

# Or from the Gradio UI -> "Fine-tune (LoRA)" tab
```

### Kebutuhan hardware fine-tuning

| Device | Works? | Notes |
|---|---|---|
| Jetson Nano (GPU) | Yes | QLoRA 4-bit, batch_size=1-2 |
| Raspberry Pi (CPU) | Slow but works | Reduce epochs, batch_size=1 |
| Any machine with GPU | Best | Full QLoRA, batch_size=4 |

### Merge adapter dan convert ke GGUF

```bash
# Merge LoRA adapter into base model
python -c "
from peft import PeftModel
from transformers import AutoModelForCausalLM
base = AutoModelForCausalLM.from_pretrained('TinyLlama/TinyLlama-1.1B-Chat-v1.0')
model = PeftModel.from_pretrained(base, './edge_study_data/lora_adapter')
merged = model.merge_and_unload()
merged.save_pretrained('./merged_model')
"

# Convert to GGUF (requires llama.cpp built locally)
python llama.cpp/convert_hf_to_gguf.py ./merged_model/ --outtype f16
./llama.cpp/llama-quantize ./merged_model/ggml-model-f16.gguf \
  ./edge_study_data/models/tinyllama-finetuned.Q4_K_M.gguf Q4_K_M
```

Setelah itu, update `LLM_GGUF_PATH` di line 107 agar mengarah ke model fine-tuned.

## 6. Orchestrator, Gradio UI, dan CLI

Semua fitur ini tidak memerlukan konfigurasi tambahan.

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

Anda bisa mengganti direktori data tanpa mengubah script:

```bash
export EDGESTUDY_DATA="/mnt/sdcard/edgestudy"
python edge_study_assistant.py
```

Konfigurasi ini ada di line 101.

## Struktur Direktori Lengkap

```text
edge_study_data/
├── models/
│   ├── tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf   # ~670 MB
│   └── piper/
│       ├── en_US-lessac-medium.onnx            # ~60 MB
│       └── en_US-lessac-medium.onnx.json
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

Whisper dan sentence-transformer models akan tersimpan otomatis di `~/.cache/huggingface/`.

## 7. Systemd Service

Gunakan service ini supaya aplikasi tetap berjalan di terminal dan otomatis restart jika berhenti.

### Buat file service

```bash
sudo vim /etc/systemd/system/edge_ai.service
```

### Isi file service

```ini
[Unit]
Description=Asisten Riset Nankai-Aqua-Edge Fajeri
After=network.target

[Service]
# Pastikan path ke script python sudah benar
ExecStart=/home/jetson/myProject/edgeStudy/venv/bin/python3 /home/jetson/myProject/edgeStudy/main.py
WorkingDirectory=/home/jetson/myProject/edgeStudy/
# Gunakan User=jetson sesuai prompt terminal kamu
User=jetson
Group=jetson

# Pengaturan agar otomatis restart jika crash
Restart=always
RestartSec=5

# Environment variables untuk memastikan CUDA/GPU terdeteksi
Environment="PYTHONPATH=/home/jetson/myProject/edgeStudy"
Environment="CUDA_VISIBLE_DEVICES=0"

# Agar output log bisa kita baca lewat journalctl
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

### Aktifkan service

```bash
sudo systemctl daemon-reload
sudo systemctl enable edge_ai.service
sudo systemctl start edge_ai.service
sudo systemctl status edge_ai.service
```

## Catatan

Pantau penggunaan storage secara berkala dengan `df -h`, karena model AI, cache, dan dataset riset dapat memakan ruang penyimpanan yang besar.