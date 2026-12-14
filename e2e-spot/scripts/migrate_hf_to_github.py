"""
Migrate all files from Hugging Face (Elysia211/SoccerNet-DeLTA-E2ESpot-Models)
to GitHub Repo + GitHub Releases (Uyen211/SoccerNet-DeLTA-E2ESpot-Models).

- Light files (< 45 MB and not checkpoint/archive) -> Git Repo (direct git push)
- Heavy / checkpoint files (>= 45 MB or .pth.tar/.pt/.pth/.ckpt/.zip/.bin/.safetensors) -> GitHub Release ("checkpoints")

Usage (local or Colab/Kaggle):
    Set GITHUB_TOKEN (and optionally HF_TOKEN if HF repo is private) in env or Kaggle/Colab Secrets, then run:
    python e2e-spot/scripts/migrate_hf_to_github.py
"""
import os
import shutil
import subprocess
import tempfile
import requests
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

HF_REPO_ID = os.environ.get("HF_SOURCE_REPO", "Elysia211/SoccerNet-DeLTA-E2ESpot-Models")
GH_REPO_ID = os.environ.get("GH_TARGET_REPO", "Uyen211/SoccerNet-DeLTA-E2ESpot-Models")
RELEASE_TAG = os.environ.get("GH_RELEASE_TAG", "checkpoints")
HEAVY_EXTS = (".pth.tar", ".pt", ".pth", ".ckpt", ".zip", ".tar.gz", ".bin", ".safetensors", ".onnx")
MAX_GIT_FILE_BYTES = 45 * 1024 * 1024  # 45 MB safety threshold (< 100 MB GitHub limit)


def get_secret(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient
        val = (UserSecretsClient().get_secret(name) or "").strip()
        if val:
            return val
    except Exception:
        pass
    try:
        from google.colab import userdata
        val = (userdata.get(name) or "").strip()
        if val:
            return val
    except Exception:
        pass
    return ""


def is_heavy_file(rel_path: str, abs_path: str) -> bool:
    low = rel_path.lower()
    if any(low.endswith(ext) for ext in HEAVY_EXTS):
        return True
    return os.path.getsize(abs_path) >= MAX_GIT_FILE_BYTES


def get_or_create_release(repo_id: str, tag: str, token: str) -> dict:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    r = requests.get(f"https://api.github.com/repos/{repo_id}/releases/tags/{tag}", headers=headers, timeout=30)
    if r.status_code == 200:
        return r.json()
    if r.status_code == 404:
        r2 = requests.post(
            f"https://api.github.com/repos/{repo_id}/releases",
            headers=headers,
            json={
                "tag_name": tag,
                "name": f"Model Checkpoints ({tag})",
                "body": "Automated storage for model checkpoints and large archives (>45MB / .pt / .pth.tar / .zip).",
                "draft": False,
                "prerelease": False,
            },
            timeout=30,
        )
        r2.raise_for_status()
        return r2.json()
    r.raise_for_status()
    return {}


def list_release_assets(repo_id: str, release_id: int, token: str) -> dict:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    assets = {}
    page = 1
    while True:
        r = requests.get(
            f"https://api.github.com/repos/{repo_id}/releases/{release_id}/assets?per_page=100&page={page}",
            headers=headers,
            timeout=30,
        )
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        for a in batch:
            assets[a["name"]] = a
        if len(batch) < 100:
            break
        page += 1
    return assets


def upload_release_asset(repo_id: str, release: dict, assets_map: dict, local_path: str, asset_name: str, token: str):
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    if asset_name in assets_map:
        old_id = assets_map[asset_name]["id"]
        del_r = requests.delete(
            f"https://api.github.com/repos/{repo_id}/releases/assets/{old_id}",
            headers=headers,
            timeout=30,
        )
        if del_r.status_code not in (200, 204, 404):
            del_r.raise_for_status()

    upload_url = release["upload_url"].split("{")[0]
    up_headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/octet-stream",
        "Accept": "application/vnd.github+json",
    }
    with open(local_path, "rb") as f:
        r = requests.post(
            f"{upload_url}?name={asset_name}",
            headers=up_headers,
            data=f,
            timeout=600,
        )
    r.raise_for_status()
    assets_map[asset_name] = r.json()


def run_git(cmd, cwd):
    res = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"Git error ({' '.join(cmd)}): {res.stderr.strip() or res.stdout.strip()}")
    return res.stdout.strip()


def main():
    gh_token = get_secret("GITHUB_TOKEN")
    hf_token = get_secret("HF_TOKEN") or None
    if not gh_token:
        raise RuntimeError("Missing GITHUB_TOKEN! Set env GITHUB_TOKEN or Kaggle/Colab Secret GITHUB_TOKEN.")

    work_dir = tempfile.mkdtemp(prefix="hf_to_gh_")
    hf_dir = os.path.join(work_dir, "hf_snapshot")
    gh_dir = os.path.join(work_dir, "gh_repo")
    print(f"[1/4] Downloading Hugging Face repo: {HF_REPO_ID} ...")
    snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="model",
        local_dir=hf_dir,
        token=hf_token,
    )

    print(f"[2/4] Cloning GitHub repo: {GH_REPO_ID} ...")
    remote_url = f"https://x-access-token:{gh_token}@github.com/{GH_REPO_ID}.git"
    clone_res = subprocess.run(["git", "clone", "--depth", "1", remote_url, gh_dir], text=True, capture_output=True)
    if clone_res.returncode != 0:
        os.makedirs(gh_dir, exist_ok=True)
        run_git(["git", "init", "-b", "main"], cwd=gh_dir)
        run_git(["git", "remote", "add", "origin", remote_url], cwd=gh_dir)
    run_git(["git", "config", "user.name", "SoccerCommentator-Sync"], cwd=gh_dir)
    run_git(["git", "config", "user.email", "sync@soccercommentator.local"], cwd=gh_dir)

    git_files = []
    release_files = []
    for root, dirs, files in os.walk(hf_dir):
        dirs[:] = [d for d in dirs if d not in (".git", ".huggingface", ".cache")]
        for fn in files:
            if fn.startswith(".git"):
                continue
            abs_p = os.path.join(root, fn)
            rel_p = os.path.relpath(abs_p, hf_dir).replace("\\", "/")
            if is_heavy_file(rel_p, abs_p):
                release_files.append((rel_p, abs_p))
            else:
                git_files.append((rel_p, abs_p))

    print(f"[3/4] Copying {len(git_files)} light files to Git repo & pushing...")
    for rel_p, abs_p in git_files:
        dst_p = os.path.join(gh_dir, rel_p)
        os.makedirs(os.path.dirname(dst_p), exist_ok=True)
        shutil.copy2(abs_p, dst_p)

    # Ensure branch main exists
    run_git(["git", "checkout", "-B", "main"], cwd=gh_dir)
    run_git(["git", "add", "-A"], cwd=gh_dir)
    status = run_git(["git", "status", "--porcelain"], cwd=gh_dir)
    if status:
        run_git(["git", "commit", "-m", f"Migrate {len(git_files)} files from HF {HF_REPO_ID}"], cwd=gh_dir)
        run_git(["git", "push", "-u", "origin", "main"], cwd=gh_dir)
        print(f"      Pushed {len(git_files)} files to GitHub repo {GH_REPO_ID}.")
    else:
        print("      Git repo already up-to-date.")

    print(f"[4/4] Uploading {len(release_files)} heavy/checkpoint files to GitHub Release '{RELEASE_TAG}'...")
    release = get_or_create_release(GH_REPO_ID, RELEASE_TAG, gh_token)
    assets_map = list_release_assets(GH_REPO_ID, release["id"], gh_token)
    for idx, (rel_p, abs_p) in enumerate(release_files, 1):
        asset_name = rel_p.replace("/", "__")
        size_mb = os.path.getsize(abs_p) / (1024 * 1024)
        print(f"      [{idx}/{len(release_files)}] Uploading {asset_name} ({size_mb:.2f} MB)...")
        upload_release_asset(GH_REPO_ID, release, assets_map, abs_p, asset_name, gh_token)

    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"[DONE] Migration complete: {len(git_files)} Git files + {len(release_files)} Release assets -> https://github.com/{GH_REPO_ID}")


if __name__ == "__main__":
    main()
