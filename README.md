# ner-ocr-docext

Batch field extraction from scanned documents with
[NanoNets/docext](https://github.com/NanoNets/docext). A vision-language model
(Qwen2.5-VL by default) reads each page directly; there is no separate OCR step.

**Input:** directories of single-page TIFFs, each with a list of fields to extract.
**Output:** one CSV per directory, one row per (file, field):

```
filename,entity_type,value,confidence,error
doc001.tiff,invoice_number,INV-2024-001,98,
```

`confidence` appears only if enabled. `error` is filled when a document fails;
the run carries on.

The model-name prefix picks the backend:

| Where | Backend | Image | Model prefix |
|---|---|---|---|
| Local (Mac) | Ollama | `Dockerfile.dev` | `ollama/` |
| Production (TRE) | vLLM on a CUDA GPU | `Dockerfile` (amd64) | `hosted_vllm/` |

## Local run (Mac, Ollama)

```bash
brew install ollama && ollama serve &
ollama pull qwen2.5vl

docker build -f Dockerfile.dev -t ner-ocr-docext:dev .
docker run --rm \
  -v "$PWD/config.dev.yaml":/app/config.yaml \
  -v "$PWD/data":/data \
  ner-ocr-docext:dev --config /app/config.yaml
```

Put TIFFs in `data/input/sample/`. CSVs are written to `data/output/`.

To run Ollama in Docker too (CPU only, slower):

```bash
docker compose -f docker-compose.dev.yml up -d ollama
docker compose -f docker-compose.dev.yml exec ollama ollama pull qwen2.5vl
docker compose -f docker-compose.dev.yml run --rm app
```

## Production run (TRE, vLLM)

The TRE is offline and x86_64, so prepare everything on a networked machine.

**1. Check the GPU driver.** In the TRE, `nvidia-smi` must report CUDA ≥ 12.4.
For an older driver, rebuild with `--build-arg CUDA_IMAGE=nvidia/cuda:<version>-runtime-ubuntu22.04`.

**2. Build and export (networked machine).**

```bash
pip install huggingface_hub
./scripts/download_model.sh Qwen/Qwen2.5-VL-7B-Instruct-AWQ   # repeat for more models
./scripts/export_model.sh                                     # -> models.tar.gz
./scripts/export_image.sh                                     # -> ner-ocr-docext-amd64.tar.gz
```

To bake one model into the image instead of shipping `models.tar.gz`:

```bash
BAKE_MODEL=true HUGGING_FACE_HUB_TOKEN=<token> \
  MODEL_REPO=Qwen/Qwen2.5-VL-7B-Instruct-AWQ ./scripts/export_image.sh
```

**3. Load in the TRE.** Allow about 25 GB free disk.

```bash
tar -xzf models.tar.gz                        # -> ./models/hf_cache/
podman load -i ner-ocr-docext-amd64.tar.gz    # or docker load
```

**4. Run.**

```bash
docker run --rm --gpus all --shm-size=16g --security-opt label=disable \
  -v "$PWD/models/hf_cache":/models/hf_cache \
  -v "$PWD/config.yaml":/app/config.yaml \
  -v "$PWD/data":/data \
  ner-ocr-docext:amd64 --config /app/config.yaml
```

- `--gpus '"device=0"'` pins one GPU. For several GPUs, run one container per
  GPU, each with a config covering a subset of jobs.
- `--security-opt label=disable` is for SELinux hosts; drop it otherwise.
- Omit the `hf_cache` mount if the model is baked in.
- Raise `--shm-size` on a `bus error`.

The container runs offline (`HF_HUB_OFFLINE=1`). The default 7B AWQ model needs
about 16 GB of GPU memory.

## Configuration

Copy `config.example.yaml` to `config.yaml` (it documents every option).
`config.dev.yaml` is ready for Ollama.

```yaml
model:
  name: "hosted_vllm/Qwen/Qwen2.5-VL-7B-Instruct-AWQ"
extraction:
  concurrency: 4          # documents in flight; main speed lever on GPU (try 8–32)
  max_img_size: 2048      # lower = faster and less memory, but small text may be lost
  confidence: none        # none | binary | numeric (the last two ~double run time)
  rotate: 0               # default clockwise rotation in degrees
jobs:
  - name: invoices
    input_dir: /data/input/invoices
    output_csv: /data/output/invoices.csv
    rotate: 90            # optional per-job override
    fields:
      - name: invoice_number
        description: "The unique invoice number"   # descriptions guide the model
      - supplier_name                              # a bare name also works
```

CLI flags override the config: `--model`, `--server-host`, `--server-port`,
`--work-dir`, `--log-level`, `--verbose`.

If the GPU runs out of memory, lower `model.max_model_len`,
`extraction.max_img_size` or `model.gpu_memory_utilization`, or use a smaller model.

## Notebooks

- `notebooks/rotation_test.ipynb`: preview a rotation angle.
- `notebooks/postprocess.ipynb`: turn the long CSVs into one cleaned wide CSV per
  dataset. Edit its `DATASETS` list for your data.

## Tests

```bash
pip install pytest pyyaml pillow pandas
pytest
```

docext is stubbed, so no GPU is needed.

## Limitations

- Only the first frame of a multi-page TIFF is read.
- Results depend on field descriptions. Be specific and give formats (e.g. "date as YYYY-MM-DD").
- Use Ollama for development only; production results need vLLM on a GPU.
- `data/`, `models/`, CSVs and TIFFs are gitignored. Never commit them.
