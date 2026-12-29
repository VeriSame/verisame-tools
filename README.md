# VeriSame tools

Scripts that rebuild published AI model files from their stated inputs and compare the two. Results are at
[verisame.com](https://verisame.com).

| File | What it does |
| --- | --- |
| `verify-gguf.sh` | Rebuilds a compressed GGUF file and compares it with the published one |
| `verify-lineage.sh` | Converts an original model and compares it with a publisher's full-precision GGUF |
| `tools/ggufcheck.py` | Compares two GGUF files: every tensor, all metadata and the layout |
| `add-result.py` | Prepares a result page for verisame.com. It needs a copy of the website repository in `publish/site` |
| `models/` | One settings file per check: exact revisions, hashes and versions |
| `Containerfile*`, `locks/` | The pinned build environments |
| `tools/count/` | Counts which popular GGUF repositories publish the inputs a rebuild needs |

## Run a check

You need Linux, Podman, Python 3 and curl. Files go in `runs/`, and can take many gigabytes.

```bash
bash verify-gguf.sh setup   bartowski-lfm2.5-1.2b
bash verify-gguf.sh rebuild bartowski-lfm2.5-1.2b run1 plain
bash verify-gguf.sh test    bartowski-lfm2.5-1.2b run1
```

`test` changes one bit in a copy of the rebuilt file. The checker must notice.

**For the Nemotron check,** first download bartowski's own `llama-quant.cpp`, which is not included here:

```bash
mkdir -p verification-targets/lesson-06
curl --fail --location --output verification-targets/lesson-06/bartowski.cpp https://raw.githubusercontent.com/bartowski1182/quantization-config/key-3bf8b43e20a68f0b/llama.cpp/llama-quant.cpp
```

The build stops unless its SHA-256 is `7247df8dd313738cb26a6d6a39852804a36fa32acdc219333fa616b5fd93090d`.

## Test the scripts

These use small made-up files and download nothing.

```bash
python3 verification-targets/lesson-07-comparison-tests.py
python3 verification-targets/lesson-07-workflow-tests.py
```

## What a match means

The published file follows from its stated inputs. It does not mean that the model is safe, or show how it was trained.

Written by Daniel Andrei R. Garcia, working with AI coding agents. Licensed under the [Apache License 2.0](LICENSE).
