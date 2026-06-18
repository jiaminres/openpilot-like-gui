from huggingface_hub import HfApi, hf_hub_download


if __name__ == "__main__":
    repo_id = "Qwen/Qwen3.6-35B-A3B"
    cache_dir = "/mnt/c/Users/13642/.cache/huggingface/hub"

    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    files = sorted(s.rfilename for s in info.siblings)

    for index, filename in enumerate(files, start=1):
        print(f"[{index:02d}/{len(files):02d}] {filename}", flush=True)
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=cache_dir,
            force_download=False,
        )
        print(f"  -> {path}", flush=True)
