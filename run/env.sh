# Settings shared by the run scripts (sourced from the repository root, not run). Values come from .env (see .env.example);
# the defaults below are the setup of the lab computer the tests were run on.
[ -f .env ] && { set -a; . ./.env; set +a; }
: ${PY:=python3}                                                   # e.g. PY="uv run -q --with openpyxl python3"
: ${OSS_URL:=http://127.0.0.1:8083/v1/chat/completions}
: ${GEMMA_URL:=http://127.0.0.1:8092/v1/chat/completions}
: ${GEMMA_MODEL:=gemma-4-26B-A4B-it-UD-Q4_K_XL}
: ${GLIMMER_URL:=http://127.0.0.1:1235/v1/chat/completions}
: ${GLIMMER_MODEL:=meta/muse-glimmer}
: ${MODELS_DIR:=$HOME/llm-models}                                  # folder with the GGUF model files
: ${LLAMA_SERVER:=$HOME/src/llama.cpp/build/bin/llama-server}
OSS_HEALTH=${OSS_URL%/v1/*}/health; GEMMA_HEALTH=${GEMMA_URL%/v1/*}/health      # llama.cpp health addresses
export PY OSS_URL GEMMA_URL GEMMA_MODEL GLIMMER_URL GLIMMER_MODEL MODELS_DIR LLAMA_SERVER
