# Qwen3-Embedding-0.6B

<p align="center">
  <a href="https://huggingface.co/APLUX-Pandora/Qwen3-Embedding-0.6B"><img src="https://img.shields.io/badge/Hugging%20Face-QWEN3--EMBEDDING--0.6B-E3B800?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=555555" alt="Hugging Face: Qwen3-Embedding-0.6B"></a>
  <a href="https://github.com/APLUX-Pandora/qwen3-embedding-0.6b-demo"><img src="https://img.shields.io/badge/GitHub-QWEN3--EMBEDDING--0.6B-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=555555" alt="GitHub: Qwen3-Embedding-0.6B"></a>
</p>

Encode queries and documents as normalized vectors for semantic search and local RAG on compatible Qualcomm NPUs using the PNPU runtime.

Based on [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B).

**Demo recording:** reserved for a post-release recording.

## 1. Install

Clone the Demo and enter its root directory:

```bash
git clone https://github.com/APLUX-Pandora/qwen3-embedding-0.6b-demo.git
cd qwen3-embedding-0.6b-demo
```

### Prepare the device

Use a compatible Linux device with Aidlux LMS and the required drivers, DSP firmware and BSP/FastRPC support. The SDK includes its PNPU runtime libraries; no separate runtime installation or path configuration is required.

Check the activation:

```bash
sudo lms check
```

Continue only when it returns true.

Install the system packages the Demo needs:

```bash
sudo apt install python3-venv
```

### Install the Demo and SDK

Use Python 3.10–3.12. Create and activate the Demo environment, then install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the SDK, the Web Demo and the Hugging Face CLI. To use only the SDK in your own application, see the [SDK installation](sdk/README.md#install).

## 2. Get the model

Download the encrypted `.pnpu` model file — a single file works across all supported devices; see the [targets table](docs/MODEL_SETUP.md#targets).

For a private model, run `hf auth login` first.

```bash
hf download APLUX-Pandora/Qwen3-Embedding-0.6B --local-dir models --include "targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu"
```

## 3. Run the Web Demo

```bash
bash demo/run.sh --model-file models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu --port 7860
```

Open `http://<device-ip>:7860/` and compare sentence similarity or search documents across languages. Stop it with `Ctrl+C`. See the [Web Demo guide](demo/README.md).

## 4. Python Usage

In the same environment, from the Demo root:

```python
from pandora_qwen3_embedding_0_6b import EmbeddingModel

with EmbeddingModel.from_pretrained("models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu") as model:
    query = model.encode("How can I cancel inference?", prompt_name="query")
    documents = model.encode(["Click Stop to cancel generation.", "Model files stay on device."])
    print(documents @ query)
```

More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md).

## 5. OpenAI API

Call Qwen3-Embedding-0.6B from any OpenAI client. Start the server on the device (default port `7861`):

```bash
sh openai/start.sh --model-file models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu
```

In a second terminal on the device, from the Demo root (the environment from section 1 already includes `openai`):

```bash
source .venv/bin/activate
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:7861/v1", api_key="local")
response = client.embeddings.create(
    model="qwen3-embedding-0.6b",
    input="How can I cancel inference?",
    extra_body={"prompt_name": "query"},
)
print(len(response.data[0].embedding), response.usage.prompt_tokens)
```

More in the [OpenAI API guide](openai/README.md): query prompts, persistent RAG indexing, curl, and calls from other machines.

## Documentation

- [Model setup](docs/MODEL_SETUP.md): device requirements, targets, download and folder layout
- [Python API](sdk/PYTHON_API.md): every public class, method and parameter
- [Runtime API](sdk/RUNTIME_API.md): CPU affinity, performance mode and NPU device selection
- [C ABI](docs/C_ABI.md): native integration
- [Examples](examples/README.md): runnable Python retrieval and RAG examples
- [OpenAI API guide](openai/README.md): Embeddings HTTP server, curl and client examples
- [Web Demo guide](demo/README.md): browser demo startup and options

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and [LICENSES](LICENSES/).
