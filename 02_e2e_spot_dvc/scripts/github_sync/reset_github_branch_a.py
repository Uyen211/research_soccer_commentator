"""
Clean up old Notebook 09 (Branch A) & Notebook 10 (Branch B / Cross-DVC) runs from
Uyen211/SoccerNet-DeLTA-E2ESpot-Models on GitHub while PRESERVING step0_b0_full
(Notebook 00 baseline) and baseline_baidu_soda.

If an old monolithic 'checkpoints' release still exists, any step0_b0_full assets in it
are first moved cleanly to the 'step0-b0-full' release before removing 'checkpoints'.

Usage (local PowerShell or Colab/Kaggle):
    $env:GITHUB_TOKEN="ghp_..."
    python e2e-spot/scripts/reset_github_branch_a.py
"""
import os
import shutil
import subprocess
import tempfile
import requests

GH_REPO_ID = os.environ.get("GH_TARGET_REPO", "Uyen211/SoccerNet-DeLTA-E2ESpot-Models")
DIRS_TO_REMOVE = [
    "step1_branch_a_spotting",
    "step2_branch_b_captioning",
    "step3_cross_dvc_3x3",
]
RELEASES_TO_DELETE = [
    "step1-branch-a",
    "step2-branch-b-stage1",
    "step2-branch-b",
    "step3-cross-dvc",
]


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


def get_or_create_release(repo_id: str, tag: str, title: str, headers: dict) -> dict:
    r = requests.get(f"https://api.github.com/repos/{repo_id}/releases/tags/{tag}", headers=headers, timeout=30)
    if r.status_code == 200:
        return r.json()
    r2 = requests.post(
        f"https://api.github.com/repos/{repo_id}/releases",
        headers=headers,
        json={"tag_name": tag, "name": title, "body": f"Automated checkpoints for {title}.", "draft": False, "prerelease": False},
        timeout=30,
    )
    r2.raise_for_status()
    return r2.json()


def delete_release_and_tag(repo_id: str, tag: str, headers: dict):
    r = requests.get(f"https://api.github.com/repos/{repo_id}/releases/tags/{tag}", headers=headers, timeout=30)
    if r.status_code == 200:
        rel_id = r.json()["id"]
        requests.delete(f"https://api.github.com/repos/{repo_id}/releases/{rel_id}", headers=headers, timeout=30)
        print(f"[RELEASE] Deleted release '{tag}'")
    r_ref = requests.delete(f"https://api.github.com/repos/{repo_id}/git/refs/tags/{tag}", headers=headers, timeout=30)
    if r_ref.status_code in (200, 204):
        print(f"[TAG] Deleted tag '{tag}'")


def main():
    token = get_secret("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("Missing GITHUB_TOKEN! Set env GITHUB_TOKEN or Kaggle/Colab Secret GITHUB_TOKEN.")

    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}

    # 1. If legacy 'checkpoints' release still exists, preserve step0_b0_full__ assets into 'step0-b0-full'
    r_old = requests.get(f"https://api.github.com/repos/{GH_REPO_ID}/releases/tags/checkpoints", headers=headers, timeout=30)
    if r_old.status_code == 200:
        old_rel = r_old.json()
        assets = old_rel.get("assets", [])
        b0_assets = [a for a in assets if a["name"].startswith("step0_b0_full__")]
        if b0_assets:
            b0_rel = get_or_create_release(GH_REPO_ID, "step0-b0-full", "Step 0: B0_full Baseline", headers)
            existing_b0 = {a["name"]: a for a in b0_rel.get("assets", [])}
            upload_url = b0_rel["upload_url"].split("{")[0]
            with tempfile.TemporaryDirectory(prefix="keep_b0_") as tmpdir:
                for a in b0_assets:
                    new_name = a["name"][len("step0_b0_full__"):]
                    if new_name in existing_b0:
                        continue
                    print(f"[PRESERVE B0] Moving {a['name']} -> step0-b0-full/{new_name} ({a['size']/(1024*1024):.1f} MB)...")
                    local_p = os.path.join(tmpdir, new_name)
                    dl_h = {"Authorization": f"Bearer {token}", "Accept": "application/octet-stream"}
                    with requests.get(a["url"], headers=dl_h, stream=True, timeout=600) as dr:
                        dr.raise_for_status()
                        with open(local_p, "wb") as f:
                            for ch in dr.iter_content(chunk_size=1024 * 1024):
                                if ch:
                                    f.write(ch)
                    up_h = {"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream", "Accept": "application/vnd.github+json"}
                    with open(local_p, "rb") as f:
                        ur = requests.post(f"{upload_url}?name={new_name}", headers=up_h, data=f, timeout=600)
                    ur.raise_for_status()
                    os.remove(local_p)
        delete_release_and_tag(GH_REPO_ID, "checkpoints", headers)

    # 2. Delete old Branch A / Branch B / Cross-DVC releases & tags
    for tag in RELEASES_TO_DELETE:
        delete_release_and_tag(GH_REPO_ID, tag, headers)

    # 3. Remove step1 / step2 / step3 folders from Git repo (keeping step0_b0_full & baseline_baidu_soda)
    with tempfile.TemporaryDirectory(prefix="clean_gh_git_") as tmpdir:
        remote_url = f"https://x-access-token:{token}@github.com/{GH_REPO_ID}.git"
        subprocess.run(["git", "clone", "--depth", "1", remote_url, tmpdir], check=True, text=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "SoccerCommentator-Trainer"], cwd=tmpdir, check=True)
        subprocess.run(["git", "config", "user.email", "trainer@soccercommentator.local"], cwd=tmpdir, check=True)
        removed = []
        for d in DIRS_TO_REMOVE:
            target = os.path.join(tmpdir, d)
            if os.path.exists(target):
                shutil.rmtree(target)
                removed.append(d)
        if removed:
            subprocess.run(["git", "add", "-A"], cwd=tmpdir, check=True)
            st = subprocess.run(["git", "status", "--porcelain"], cwd=tmpdir, text=True, capture_output=True)
            if st.stdout.strip():
                subprocess.run(["git", "commit", "-m", f"Reset old runs ({', '.join(removed)}), keep step0_b0_full"], cwd=tmpdir, check=True)
                subprocess.run(["git", "push", "origin", "main"], cwd=tmpdir, check=True)
                print(f"[GIT] Removed directories from GitHub repo: {removed}")
        else:
            print("[GIT] No old step1/step2/step3 directories found in GitHub repo.")

    print(f"[DONE] GitHub repo {GH_REPO_ID} reset cleanly (step0_b0_full preserved). Ready to train 09_NB1 & 10_NB2 from scratch.")


if __name__ == "__main__":
    main()
