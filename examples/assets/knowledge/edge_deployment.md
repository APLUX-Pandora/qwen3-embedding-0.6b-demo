# On-Device Semantic Search

Running text embeddings locally on an edge NPU keeps private notes, technical manuals, and customer records on the device without sending raw text to cloud APIs. Queries return in milliseconds even when the network is disconnected.

To keep memory usage predictable on embedded boards, keep one model instance per process and reuse the loaded OpenAI-compatible service across client scripts and web demos.
