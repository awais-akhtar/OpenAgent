# Multimodal Science

This page describes how the multimodal science workflow converts local files into typed evidence records before preparing an answer. Supported inputs include text, PDFs, equations, CSV tables, images and simulation JSON.

```mermaid
flowchart TD
  PDF[PDF or note] --> Context[Evidence context]
  Table[Table or sensor CSV] --> Context
  Image[Image] --> Pixels[Pixel measurements]
  Image --> VLM[Optional vision model]
  Pixels --> Context
  VLM --> Context
  Simulation[Simulation JSON] --> Context
  Context --> Fusion[Fusion]
  Fusion --> Verify[Numeric and consistency checks]
```

## Extraction

| Input | Handling |
|---|---|
| PDF | Text through `pypdf` if installed, truncated at 50,000 characters, with a `truncated` flag. Without `pypdf` the file is kept as metadata only. A damaged PDF is recorded, not fatal. |
| Plain text | Read as UTF-8, same 50,000 character cap. |
| CSV | Parsed into typed sensor rows. |
| Simulation JSON | Reduced to numeric outputs. |
| Image | Decoded with Pillow. Reports channel statistics, brightness, Shannon entropy of the grey histogram, edge density (fraction of pixels at or above 32 after a FIND_EDGES filter) and region measurements. Images over 16,777,216 pixels (4096 x 4096) are rejected. |

These image measurements are quantitative summaries and do not assign semantic labels.

## Vision model requests

A semantic description is optional. Ollama receives the image through its `message.images` field. An OpenAI-compatible endpoint receives `image_url` content only after explicit external approval. A text-only provider is refused rather than called without the image. Output is capped at 900 tokens. Without approval, evidence stays on the machine.
