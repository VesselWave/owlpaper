from pathlib import Path
p = Path("sl/external/hf_driver.py"); s = p.read_text()
if "SL_LOCAL_MODEL_DIR" not in s:
    s = s.replace("from sl import config\n", "import os\nfrom sl import config\n", 1)
    s = s.replace("def push(model_name: str, model, tokenizer) -> str:\n",
        "def push(model_name: str, model, tokenizer) -> str:\n"
        "    # Local patch: save beside the run instead of uploading to the Hugging Face Hub.\n"
        "    if os.getenv(\"SL_LOCAL_MODEL_DIR\"):\n"
        "        path = os.path.join(os.environ[\"SL_LOCAL_MODEL_DIR\"], model_name)\n"
        "        model.save_pretrained(path)\n"
        "        tokenizer.save_pretrained(path)\n"
        "        return path\n", 1)
    s = s.replace("def download_model(repo_name: str):\n",
        "def download_model(repo_name: str):\n    if os.path.isdir(repo_name):\n        return repo_name\n", 1)
    p.write_text(s)
