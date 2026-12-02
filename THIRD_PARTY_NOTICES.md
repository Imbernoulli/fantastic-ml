# Third-party notices

Third-party code, model weights and data in the task directories and in the tasks' images, with
their licences and sources.

## llm-conditional-memory-design

- base image pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel — BSD-3-Clause — docker.io/pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel
- nanoGPT — MIT — https://github.com/karpathy/nanoGPT @3adf61e154c3fe3fca428ad6bc3818b27a3b8291
- FineWeb sample-10BT in GPT-2 tokens — MIT on the tokenised copy's card — https://huggingface.co/datasets/kjj0/fineweb10B-gpt2 @889765ea1f903759787add96995d81171b632d0c
- GPT-2 BPE encoder files — Modified MIT License — https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/{vocab.bpe,encoder.json}
- LAMBADA test set, OpenAI copy — Modified MIT License — https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl
- WikiText-2 test in GPT-2 tokens — CC BY-SA 3.0 and GFDL — https://huggingface.co/datasets/Salesforce/wikitext @b08601e04326c79dfdd32d625aee71d232d685c3

## mlsys-delta-prefill-decomposition

- CUTLASS headers and sources — BSD-3-Clause — https://github.com/NVIDIA/cutlass @ 5c149f52a436782210263fb2f19b354443a61c6a
- flash-linear-attention — MIT — https://github.com/fla-org/flash-linear-attention @ cf9f520fcfef873534132e65e61e12d36b77ab62
- FlashInfer GDN prefill kernels — Apache-2.0 — https://github.com/flashinfer-ai/flashinfer @ beabf5004585b03da60e927bbb803acbaa62fe36
- FlashKDA kernels — MIT — https://github.com/MoonshotAI/FlashKDA @ d7e3b3a9f448500630fa60fb5200f4f9c9b1fc72
- FlashQLA kernels — MIT — https://github.com/QwenLM/FlashQLA @ a14dbf3474514e1674526431e960325f72081e9f
- Kachua GDN prefill kernel — none — https://github.com/romitjain/kachua-mlsys @ 34fac5f0b9c9aaab9044ab3bb8198ef4604d5527
- FlashInfer-Bench MLSys 2026 contest traces — Apache-2.0 — https://huggingface.co/datasets/flashinfer-ai/mlsys26-contest @ 5e832ce88dd1013032b22a0e942979d7d2769cc3

## Licence texts of code in the task directories

### nanoGPT

```text
MIT License

Copyright (c) 2022 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### fla-prefill

```text
MIT License

Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
