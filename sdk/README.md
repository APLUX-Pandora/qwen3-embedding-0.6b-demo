# Qwen3-Embedding-0.6B SDK

Python and C SDK for running Qwen3-Embedding-0.6B on compatible Qualcomm NPUs via the PNPU runtime.

## What's included

| Path | Contents |
| --- | --- |
| `include/` | C ABI headers (`pandora_embedding.h`, `pandora_runtime.h`) |
| `lib/` | Single statically merged native SDK library (`libqwen3_embedding_0_6b.so`) and `lib/pnpu/` DSP support libraries |
| `python/` | `pandora_qwen3_embedding_0_6b` Python package |
| `wheels/` | Bundled `pandora-runtime` and `pandora-openai` wheels |
| `SHA256SUMS` | Checksums for all delivered SDK files |

## Install

In your application's activated Python 3.10–3.12 environment, from the Demo root:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
python -m pip install ./sdk
```

The device must pass `sudo lms check`. The SDK does not install LMS or drivers and does not download models; see [Get the model](../README.md#2-get-the-model).

## Usage

After downloading the `.pnpu` model file (see [Model setup](../docs/MODEL_SETUP.md)):

```python
from pandora_qwen3_embedding_0_6b import EmbeddingModel

with EmbeddingModel.from_pretrained("models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu") as model:
    query = model.encode("How can I cancel inference?", prompt_name="query")
    documents = model.encode(["Click Stop to cancel generation.", "Model files stay on device."])
    print(documents @ query)
```

## Documentation

- [Python API](PYTHON_API.md)
- [Runtime API](RUNTIME_API.md)
- [C ABI](../docs/C_ABI.md)
- [Model setup](../docs/MODEL_SETUP.md)
