# Third-Party Notices

HaoMana's own source code (Rust engine, OpenCL/XMX kernels, server and scripts) is licensed under the MIT License.

Parts of this repository are derived from or reference the following third-party projects:

## Aila / Aurex

- Project: Aila (<https://github.com/Blackwood416/Aila>) and its Aurex kernel library
- License: MIT
- Copyright: Copyright (c) 2026 Blackwood416

Derived portions in this repository include:

- `engine/kernels/src/xmx_gemm.cpp` — BF16 grouped GEMM (`GroupedGemmBf16Xe2SlmKernel` port) and related kernel
  layouts adapted from Aila/Aurex.
- `patches/` — patches against the Aila engine tree. The patch files contain no standalone upstream source;
  apply them to a checkout of the upstream project obtained separately.

The upstream MIT license text is reproduced below and applies to those portions:

```
MIT License

Copyright (c) 2026 Blackwood416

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

## Other references

- `docs/借鉴-engine-tuning-kit-可迁移思路-2026-12-20.md` discusses ideas from
  <https://github.com/1314521gjy/engine-tuning-kit> (Apache-2.0). No code from that project is included;
  the document is an analysis only.
- Model weights are not included in this repository.
