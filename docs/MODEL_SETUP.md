# Model setup

## Device requirements

- A compatible Linux device with Aidlux LMS (`sudo lms check` returns true), drivers, DSP firmware and BSP/FastRPC support.
- Python 3.10–3.12 in the Demo environment (see [Install](../README.md#1-install)).
- The SDK includes its PNPU runtime libraries and DSP support files. No separate NPU runtime installation or path configuration is required.

## Targets

One universal encrypted `.pnpu` model file covers all supported Qualcomm SoCs:

| SoC | Model file |
| --- | --- |
| QCS8550 | `targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu` |
| QCS9075 (IQ9) | `targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu` |
| QCS8625 | `targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu` |
| QCS8275 (IQ8) | `targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu` |

## Download

From the Demo root, in the activated environment, download the encrypted `.pnpu` model file:

```bash
hf download APLUX-Pandora/Qwen3-Embedding-0.6B --local-dir models --include "targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu"
```

Run `hf auth login` first if the repository is private.

## Folder layout

After the download, `models/` looks like this:

```text
models/
└── targets/
    └── pnpu/
        └── Qwen3-Embedding-0.6B-Q8_0.pnpu
```

## PNPU backend

- **Source**: download from `APLUX-Pandora/Qwen3-Embedding-0.6B` under `targets/pnpu/`.
- **Available variant**: `Qwen3-Embedding-0.6B-Q8_0.pnpu` (1024-dimensional unit vectors, up to 8192 input tokens, embedded vocabulary).
- **Explicit path loading**: pass the `.pnpu` path directly to `EmbeddingModel.from_pretrained("models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu")`, `sh openai/start.sh --model-file ...`, or `bash demo/run.sh --model-file ...`.
- **Protected loading**: only fully encrypted `.pnpu` packages verified with live Aidlux LMS authorization are accepted; plaintext or tampered model files are rejected at load time.

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| `PNPU model file not found` | Run the `hf download` command above from the Demo root and pass the exact `.pnpu` path. |
| `Model authorization rejected` | Run `sudo lms check` and confirm the device license is active. |
| `Plaintext and non-PNPU files are not supported` | Download the official encrypted `.pnpu` file from `APLUX-Pandora/Qwen3-Embedding-0.6B`. |
| `Address already in use` | Pass another `--port` to `openai/start.sh` or `demo/run.sh`, or stop the existing process. |
