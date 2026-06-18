import json
import urllib.request
from pathlib import Path


REPO_ID = "Qwen/Qwen3.6-35B-A3B"
API_URL = f"https://huggingface.co/api/models/{REPO_ID}"
RESOLVE_BASE = f"https://huggingface.co/{REPO_ID}/resolve/main"


def main() -> None:
    out_path = Path("logs/qwen3_6_35b_a3b_aria2.urls")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(API_URL, timeout=60) as resp:
        model_info = json.load(resp)

    filenames = sorted(s["rfilename"] for s in model_info["siblings"])

    with out_path.open("w", encoding="utf-8") as f:
        for filename in filenames:
            f.write(f"{RESOLVE_BASE}/{filename}\n")
            f.write(f"  out={filename}\n")

    print(out_path)


if __name__ == "__main__":
    main()
