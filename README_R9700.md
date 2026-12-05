# YASAKANI Qwen4-35B-A3B on AMD Radeon AI PRO R9700 (RDNA 4)

This branch is a fork of [YASAKANI](https://github.com/yasakani-dev/yasakani) 0.6.5 (Apache License 2.0) that runs the
Qwen4-35B-A3B engine on an AMD Radeon AI PRO R9700 (RDNA 4, gfx1201, 32 GB) with HIP/ROCm.

- The CUDA engine of Qwen4-35B-A3B is ported to HIP (`-DYSKN_HIP=ON -DYSKN_WITH_QWEN4=ON`).
- The kernels were then tuned for RDNA 4 (WMMA int8/FP16/BF16, larger prefill chunks, fused decode kernels) by an
  automated change, build and score loop, which kept a change only when the quality checks below passed.
- `yasakani serve` also answers the Anthropic Messages API (`POST /v1/messages`, `/v1/messages/count_tokens`; the key can
  come as `x-api-key`) next to the OpenAI-compatible API, and has a live speed page at `GET /monitor`.

Tested on one machine only: Radeon AI PRO R9700 32 GB, Ubuntu 26.04, Linux 7.0, ROCm 7 (see "Build").
NVIDIA users should use the upstream release; the CUDA build of these kernels has not been re-tested.

## Speed (R9700, measured by the scoring script of the tuning loop)

| | upstream port before tuning | this branch |
|---|---|---|
| prefill 8K tokens | 435 tok/s | 4,694 tok/s |
| prefill 32K / 64K / 128K | 390 / - / - | 4,587 / 4,498 / 4,347 tok/s |
| decode, with the DFlash2 drafter | did not run (hang) | 200 tok/s |
| decode, no drafter | 53 tok/s | 137 tok/s |
| decode after an 8K / 128K-token context | - | 128 / 118 tok/s |

A follow-up turn of an 81K-token conversation is answered from the prefix cache (0.1 s to the first answer in our test).

## Quality checks every kept change passed

- Next-token probabilities, teacher-forced along five fixed texts (English, Japanese, Python, a Japanese chat, an 8K-token
  text), stay within a mean KL of 0.03 of the starting build, and the top-1 token agrees where the choice is clear.
- Greedy decode equals token-by-token prefill; prefill logits are bit-identical across runs.
- 30 Japanese questions: foreign words mixed into Japanese sentences may not exceed 12 (the starting build has 8).
  Qwen4 itself sometimes puts an English word into a Japanese sentence; this branch does not fix that.

## Build

Needs Linux, a ROCm 7 SDK with gfx1201 support, CMake, Ninja and Python 3.10 or newer. We built with the pip ROCm SDK:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install --pre --index-url https://rocm.nightlies.amd.com/v2/gfx120X-all/ "rocm[libraries,devel]"
pip install numpy tokenizers jinja2 tiktoken
ROCM=$(rocm-sdk path --root)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DYSKN_HIP=ON -DYSKN_WITH_QWEN4=ON \
      -DROCM_ROOT=$ROCM -DYSKN_HIP_ARCHITECTURES=gfx1201 -DCMAKE_CXX_COMPILER=$ROCM/lib/llvm/bin/clang++
cmake --build build -j --target yskn_qwen4      # -> build/bin/libyskn_qwen4.so
```

A system ROCm 7 install (`/opt/rocm`) should work the same way with `-DROCM_ROOT=/opt/rocm`, but we have not tried it.
On our machine the HIP runtime of the pip SDK crashed at start (in `hsa_init`), so we run with the ROCm 7 HIP runtime
libraries of another ROCm application put first on `LD_LIBRARY_PATH`; a system ROCm 7 install should serve the same way.

A prebuilt `libyskn_qwen4.so` for gfx1201 is attached to the GitHub release of this branch.

## Model

The model is the upstream one: [yasakani-dev/Qwen4-35B-A3B-YASAKANI](https://huggingface.co/yasakani-dev/Qwen4-35B-A3B-YASAKANI).
Download into one folder: `config.json`, `generation_config.json`, `preprocessor_config.json`, `processor_config.json`,
`tokenizer_config.json`, `tiktoken.model`, `qwen4-35b-a3b-max-quality-32gb.yskn`, `qwen4.ple8`, `q4_dflash2_q8.yskn`
(the drafter) and, for images, `qwen4_vision_q8.yskn`.

Memory: about 25 GiB of VRAM, and 19 GiB of pinned host RAM for the PLE table (32 GB of RAM or more).

## Run

```bash
. tools/hip/r9700_env.sh . ~/models/qwen4-yskn
python -m yasakani chat                                         # chat in the terminal
YASAKANI_API_KEY=choose-a-key python -m yasakani serve --host 0.0.0.0 --port 8080
```

Claude Code can use the server: `ANTHROPIC_BASE_URL=http://<host>:8080` with the key as `ANTHROPIC_API_KEY`.
The server answers one request at a time (`--parallel` is not supported for Qwen4 yet); others wait in line.

## Known limits

- Tested only on the R9700. Other RDNA 4 cards (gfx1201) may work; RDNA 3 and older will not run these kernels.
- Prefill longer than 16K tokens allocates an extra scratch buffer (about 270 MB at 128K); without free VRAM it falls
  back to the slower path.
- One request at a time.

## License

Apache License 2.0, like upstream (see `LICENSE`). The files this branch changes are listed by
`git diff v0.6.5 r9700-qwen4 --stat`; the HIP port and the RDNA 4 kernels are marked with `__HIP_PLATFORM_AMD__`.
