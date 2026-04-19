Step 0 -- Environment Setup

# Create project directory
cd /Users/mymac/Master_Degree/experiment/EdgeStudy

# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
The requirements.txt is already configured. Some packages need special build flags depending on your hardware:


# setelah daaset sudah di latih untuk mengamankan jalankan ini 
python3 merge_model.py

python ~/edgeStudy/convert_hf_to_gguf.py     ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert     --outtype f16     --outfile ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-f16.gguf     --verbose


./bin/llama-quantize     ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-f16.gguf     ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-Q4_K_M.gguf     Q4_K_M
ls -lh ~/edgeStudy/edge_study_data/models/*.gguf
rm ~/edgeStudy/edge_study_data/models/TinyLlama-Fajeri-Expert-f16.gguf
df -h ~/edgeStudy

# For Raspberry Pi / CPU-only:
pip install llama-cpp-python

# For Apple Silicon (Metal GPU acceleration):
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python

# For Jetson Nano / NVIDIA GPU:
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python

1. LLMEngine (line 107-110)
Download the model:

# Download langsung wheel dari NVIDIA
sudo apt-get update
sudo apt-get install -y libopenblas-base libopenmpi-dev libomp-dev
pip3 install Cython

# bisa gunakan link ini untuk donwload dependensi yang support dengan jetson orin nano 
https://pypi.jetson-ai-lab.io/jp6/cu126/

https://pypi.jetson-ai-lab.io/jp6/cu126/llama_cpp_python-0.3.14-cp310-cp310-linux_aarch64.whl

pip3 install --no-cache-dir --extra-index-url https://pypi.nvidia.com torch==2.3.0

pip3 install --no-cache-dir --extra-index-url https://pypi.nvidia.com torchvision==0.18.0


python3 -c "
import torch
print('PyTorch ver :', torch.__version__)
print('CUDA aktif  :', torch.cuda.is_available())
print('GPU name    :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
"



mkdir -p ./edge_study_data/models

# Option A: TinyLlama 1.1B (recommended for <= 2GB RAM, ~670 MB)
huggingface-cli download TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF \
  tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  --local-dir ./edge_study_data/models

# Option B: Phi-2 2.7B (better quality, needs ~1.6 GB RAM)
huggingface-cli download TheBloke/phi-2-GGUF \
  phi-2.Q4_K_M.gguf \
  --local-dir ./edge_study_data/models
Tune for your hardware by editing line 107-110:

Parameter	Raspberry Pi 4	Raspberry Pi 5	Jetson Nano	Old Android
LLM_GGUF_PATH	TinyLlama Q4_K_M	TinyLlama Q4_K_M	Phi-2 Q4_K_M	TinyLlama Q4_K_M
LLM_CONTEXT_LENGTH	1024	2048	2048	1024
LLM_THREADS	4	4	4	2
LLM_GPU_LAYERS	0	0	20 (CUDA)	0
2. STTEngine (line 116-118)
No manual download needed -- faster-whisper auto-downloads on first use.


WHISPER_MODEL_SIZE = "tiny"    # 75 MB RAM -- use this for Pi 4 / Android
WHISPER_MODEL_SIZE = "base"    # 150 MB RAM -- use this if you can afford it

WHISPER_DEVICE = "cpu"         # for Pi / Android
WHISPER_DEVICE = "cuda"        # for Jetson Nano

WHISPER_COMPUTE = "int8"       # CPU edge devices (fastest, lowest RAM)
WHISPER_COMPUTE = "float16"    # Jetson Nano with CUDA
3. TTSEngine (line 120-122)
Download a Piper voice:


mkdir -p ./edge_study_data/models/piper

# English voice (~60 MB)
wget -O ./edge_study_data/models/piper/en_US-lessac-medium.onnx \
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx"

wget -O ./edge_study_data/models/piper/en_US-lessac-medium.onnx.json \
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"
For Chinese TTS, download a Chinese voice instead:


wget -O ./edge_study_data/models/piper/zh_CN-huayan-medium.onnx \
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx"
Then update lines 121-122 to point to the Chinese model.

TTS is optional -- if the model file is missing, it silently disables and returns None.

4. RAGPipeline (line 112-127)
Embedding model (line 113) -- auto-downloaded, no config needed. For fully offline setup, pre-cache it:


python -c "from sentence_transformers import SentenceTransformer; \
           SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
Tune chunking (lines 125-127):

Parameter	Effect	Recommended
CHUNK_SIZE = 500	Characters per chunk. Smaller = more precise retrieval, more chunks	300-800
CHUNK_OVERLAP = 50	Overlap avoids splitting key sentences	10-20% of CHUNK_SIZE
TOP_K = 3	Chunks fed as context to LLM. More = richer context but uses tokens	2-5
Add your documents and build the index:


# Put your files here (supports .txt, .md, .pdf)
cp ~/thesis_draft.pdf ./edge_study_data/documents/
cp ~/course_notes/*.md ./edge_study_data/documents/

# Build the FAISS index
python edge_study_assistant.py --build-index
5. Fine-tuning (line 130-131)
Prepare your dataset as a JSONL file (one JSON object per line):


{"instruction": "Explain gradient descent", "input": "", "output": "Gradient descent is an optimization algorithm..."}
{"instruction": "Summarize this paragraph", "input": "Deep learning uses...", "output": "The paragraph describes..."}
Run fine-tuning:


# From CLI
python edge_study_assistant.py --fine-tune ./my_coursework.jsonl --epochs 3

# Or from the Gradio UI -> "Fine-tune (LoRA)" tab
Hardware requirements for fine-tuning:

Device	Works?	Notes
Jetson Nano (GPU)	Yes	QLoRA 4-bit, batch_size=1-2
Raspberry Pi (CPU)	Slow but works	Reduce epochs, batch_size=1
Any machine with GPU	Best	Full QLoRA, batch_size=4
After training, merge the adapter and convert to GGUF:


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
Then update LLM_GGUF_PATH at line 107 to point to your fine-tuned model.

6-8. Orchestrator + Gradio UI + CLI
These need no separate configuration. Just run:


# Launch the full UI (all 3 tabs)
python edge_study_assistant.py

# With custom port
python edge_study_assistant.py --port 8080

# Access from another device on your LAN
python edge_study_assistant.py --port 7860
# Then open http://<device-ip>:7860 from your phone/laptop
Environment variable override
You can change the data directory without editing the script:


export EDGESTUDY_DATA="/mnt/sdcard/edgestudy"
python edge_study_assistant.py
This is configured at line 101.

Complete directory structure after configuration

edge_study_data/
├── models/
│   ├── tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf   # ~670 MB
│   └── piper/
│       ├── en_US-lessac-medium.onnx              # ~60 MB
│       └── en_US-lessac-medium.onnx.json
├── documents/                                     # your study files
│   ├── thesis_chapter1.pdf
│   ├── lecture_notes.md
│   └── formulas.txt
├── index/                                         # auto-generated
│   ├── faiss.index
│   └── doc_store.json
└── lora_adapter/                                  # after fine-tuning
    ├── adapter_model.safetensors
    └── adapter_config.json
The Whisper and sentence-transformer models are cached automatically in ~/.cache/huggingface/.



# untuk menjalankan di terminal biar gak bentar start trus
sudo vim /etc/systemd/system/edge_ai.service

[Unit]
Description=Asisten Riset Nankai-Aqua-Edge Fajeri
After=network.target

[Service]
# Pastikan path ke script python sudah benar
ExecStart=/usr/bin/python3 /home/jetson/edge_study_assistant.py
WorkingDirectory=/home/jetson/
# Gunakan User=jetson sesuai prompt terminal kamu
User=jetson
Group=jetson

# Pengaturan agar otomatis restart jika crash
Restart=always
RestartSec=5

# Supaya bisa interaksi lewat terminal jika diperlukan
StandardInput=tty
StandardOutput=inherit
TTYPath=/dev/tty1

[Install]
WantedBy=multi-user.target


sudo systemctl daemon-reload
sudo systemctl enable edge_ai.service
sudo systemctl start edge_ai.service
sudo systemctl status edge_ai.service