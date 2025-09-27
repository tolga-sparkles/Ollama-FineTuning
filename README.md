# Ollama Modelleri için Fine-Tuning (İnce Ayarlama) Rehberi

Ollama modellerine fine-tuning yapmak, mevcut bir modeli kendi verilerinizle özelleştirmenizi sağlar. İşte adım adım fine-tuning süreci:

## 🎯 Fine-Tuning Yöntemleri

### 1. **Modelfile ile Hızlı Özelleştirme** (Başlangıç Seviye)

Bu yöntemle modelin davranışını sistem prompt'u ile özelleştirebilirsiniz.

```bash
# Örnek Modelfile oluşturun (modelfile.txt)
FROM llama2
SYSTEM """
Sen bir Türkçe teknik destek uzmanısın. 
Kullanıcılara yardımcı, profesyonel ve anlaşılır bir dille cevap ver.
Her zaman Türkçe konuş.
"""
PARAMETER temperature 0.7
PARAMETER num_ctx 4096

# Özelleştirilmiş modeli oluşturun
ollama create teknik-destek -f modelfile.txt

# Test edin
ollama run teknik-destek
```

### 2. **GGUF Formatında Fine-Tuning** (Orta Seviye)

#### Gereksinimler:
- Python 3.8+
- GPU (önerilir) veya yeterli RAM
- `llama.cpp` ve araçları

#### Adımlar:

**1. Veri Hazırlama:**
```json
[
  {
    "instruction": "Bir yazılım hatası nasıl çözülür?",
    "input": "",
    "output": "Yazılım hatalarını çözmek için öncelikle hata mesajını anlamalı...",
    "system": "Sen bir yazılım mühendisisin."
  },
  {
    "instruction": "Müşteri şikayetine nasıl yanıt verilir?",
    "input": "Ürün geç teslim edildi",
    "output": "Sayın müşterimiz, gecikme için özür dileriz...",
    "system": "Sen bir müşteri hizmetleri temsilcisisin."
  }
]
```

**2. Fine-Tuning Araçlarını Kurma:**
```bash
# llama.cpp kurulumu
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make

# Fine-tuning için gerekli Python paketleri
pip install torch transformers datasets peft accelerate
```

**3. Veriyi Hazırlama Scripti:**
```python
# prepare_data.py
import json
from datasets import Dataset

def convert_to_llama_format(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    formatted_data = []
    for item in data:
        prompt = f"<s>[INST] <<SYS>>\n{item['system']}\n<</SYS>>\n\n"
        prompt += f"{item['instruction']} {item['input']} [/INST] "
        prompt += f"{item['output']} </s>"
        formatted_data.append({"text": prompt})
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in formatted_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

convert_to_llama_format('training_data.json', 'llama_training.jsonl')
```

### 3. **LoRA (Low-Rank Adaptation) ile Fine-Tuning** (İleri Seviye)

LoRA, full fine-tuning'a göre daha hafif ve hızlı bir yöntemdir.

**1. LoRA Fine-Tuning Scripti:**
```python
# lora_finetune.py
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer
import torch

# Model ve tokenizer yükleme
model_name = "llama2"  # veya fine-tuning yapmak istediğiniz model
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# LoRA konfigürasyonu
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

# Modeli hazırlama
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)

# Training arguments
training_args = TrainingArguments(
    output_dir="./lora-llama2",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_dir="./logs",
    logging_steps=10,
    save_steps=500,
    fp16=True,
)

# Trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,  # Hazırladığınız dataset
    packing=True,
    dataset_text_field="text",
)

# Fine-tuning başlatma
trainer.train()

# Modeli kaydetme
trainer.save_model()
```

### 4. **Fine-Tuning Sonrası Modeli Ollama'ya Yükleme**

**1. GGUF Formatına Dönüştürme:**
```bash
# PyTorch modelini GGUF formatına dönüştürme
python llama.cpp/convert.py ./lora-llama2 --outtype f16 --outfile ./fine-tuned-model.gguf

# Quantization (isteğe bağlı)
./llama.cpp/quantize ./fine-tuned-model.gguf ./fine-tuned-model-q4_0.gguf q4_0
```

**2. Ollama İçin Modelfile Oluşturma:**
```bash
# Model dosyasını Ollama formatına hazırlama
FROM ./fine-tuned-model-q4_0.gguf
TEMPLATE """{{ if .System }}<s>[INST] <<SYS>>
{{ .System }}
<</SYS>>

{{ .Prompt }} [/INST]{{ else }}<s>[INST] {{ .Prompt }} [/INST]{{ end }}"""
SYSTEM """Sen fine-tuning edilmiş özel bir assistantsın."""
PARAMETER temperature 0.7
PARAMETER num_predict 2048

# Özel modeli oluşturma
ollama create benim-ozel-model -f ./modelfile
```

## 📊 Fine-Tuning İpuçları

### **Veri Kalitesi:**
- Temiz, tutarlı ve kaliteli veri kullanın
- En az 1000 örnek hedefleyin
- Veri çeşitliliğine önem verin

### **Hyperparameter Optimizasyonu:**
```python
# Optimal hyperparameterlar
optimal_params = {
    "learning_rate": 1e-4 to 5e-4,
    "batch_size": 1-4 (GPU belleğine göre),
    "epochs": 3-5,
    "warmup_steps": 100,
}
```

### **Bellek Yönetimi:**
```bash
# GPU belleği yetersizse gradient accumulation kullanın
training_args = TrainingArguments(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,  # Effective batch size = 8
)
```

## 🚀 Örnek Kullanım Senaryoları

### **1. Teknik Destek Asistanı:**
```python
training_data = [
    {
        "system": "Sen bir yazılım teknik destek uzmanısın.",
        "instruction": "Program açılmıyor ne yapmalıyım?",
        "output": "Öncelikle bilgisayarınızı yeniden başlatmayı deneyin..."
    }
]
```

### **2. Türkçe İçerik Üretici:**
```python
training_data = [
    {
        "system": "Sen bir Türkçe içerik uzmanısın.",
        "instruction": "Yapay zeka hakkında blog yazısı yaz",
        "output": "Yapay zeka, son yıllarda teknoloji dünyasının en önemli..."
    }
]
```

## ⚠️ Dikkat Edilmesi Gerekenler

1. **Lisans:** Kullandığınız modelin lisansını kontrol edin
2. **Bellek:** Fine-tuning için yeterli GPU belleği gereklidir
3. **Yedek:** İşlem öncesi modelin yedeğini alın
4. **Test:** Fine-tuning sonrası modeli kapsamlı test edin

## 🔧 Sorun Giderme

**Yaygın Hatalar ve Çözümleri:**
```bash
# CUDA out of memory
# Çözüm: Batch size'ı küçültün veya gradient accumulation kullanın

# Tokenizer hatası
# Çözüm: Tokenizer'ı doğru konfigüre edin
tokenizer.pad_token = tokenizer.eos_token

# Model yükleme hatası
# Çözüm: Modeli doğru formatta kaydettiğinizden emin olun
```
