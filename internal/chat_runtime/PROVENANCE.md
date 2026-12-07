# Chat runtime inputs

The chat script is the exact concatenation assembled by the pinned Verifiers launch module. The verifier checks the script, installed Verifiers revision and importable source files before launching a prepared runtime. [Verifiers launch source](https://github.com/PrimeIntellect-ai/verifiers/blob/3f142cc61adb4b0168d925fb44e76370d6299a37/verifiers/v1/harnesses/utils/launch.py) · [Runtime profile](profile.json) · [Verifiers license](LICENSE.verifiers)

The script lock pins the dependency graph and supported Linux wheels. The generation manifest lists the resolver arguments and the public uv archive used to produce the lock. Paths in the command are placeholders for a fresh local working directory and Python installation. The closure audit records the selected package versions, dependencies, markers and wheel metadata. [Generation manifest](generation.json) · [Dependency audit](closure-audit.json)

To evaluate a source change, compare the importable files and the main dependency lock, then prepare a fresh runtime for that source. [Preparation and validation](README.md)
