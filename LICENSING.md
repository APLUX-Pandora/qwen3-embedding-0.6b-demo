# Licensing

| Material | Applicable license |
| --- | --- |
| APLUX-authored Demo, examples, public C headers, Python bindings, and documentation | [Apache-2.0](LICENSES/Apache-2.0.txt) |
| APLUX proprietary contributions in the prebuilt embedding SDK | Pandora Model and SDK License Agreement ([English](LICENSES/Pandora-Model-SDK.en.txt), [Chinese](LICENSES/Pandora-Model-SDK.zh-CN.txt)) |
| Upstream model and tokenizer materials | [Apache-2.0](LICENSES/Apache-2.0.txt), see [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) |
| Third-party passages, documents and query annotations | MIRACL topics and relevance judgments [Apache-2.0](LICENSES/Apache-2.0.txt), MLDR queries and document IDs [MIT](LICENSES/MIT-MLDR.txt), and Wikipedia text [CC BY-SA 3.0 and 4.0](NOTICE). See the [examples source and license notes](examples/README.md#reference). |
| Qualcomm QNN runtime | [Qualcomm QNN terms](sdk/lib/qnn248/LICENSE.pdf) |
| Qualcomm Genie 2.48 from the Qualcomm AI Runtime SDK (QAIRT), with APLUX modifications, compiled into the SDK library | Qualcomm AI Stack License, the same terms as the QNN runtime from that SDK: [LICENSE.pdf](sdk/lib/qnn248/LICENSE.pdf) |
| Hugging Face Tokenizers and the Rust crates compiled into the SDK library | Apache-2.0 for Tokenizers; each crate under its own terms. See the [crate list and license texts](LICENSES/Tokenizer-Third-Party-Notices.txt) |
| OpenSSL (libcrypto) and JSON for Modern C++, compiled into the SDK library | [OpenSSL](LICENSES/OpenSSL.txt), [MIT](LICENSES/nlohmann-json.txt) |
| Bundled `pandora-runtime` and `pandora-openai` wheels (`sdk/wheels/`), and `openai/HTTP_API.md` copied unchanged from the `pandora-openai` wheel | Apache-2.0; each wheel carries its own LICENSE and NOTICE |

Use of the protected model on a device requires a valid Aidlux LMS permit. The Pandora agreement covers contributions APLUX is entitled to license. Third-party components retain their own terms. See [NOTICE](NOTICE) and [LICENSES](LICENSES/).
