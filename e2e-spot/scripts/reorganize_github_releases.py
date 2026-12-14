"""
Reorganize assets currently dumped inside the single 'checkpoints' release on
Uyen211/SoccerNet-DeLTA-E2ESpot-Models into clean per-stage/branch Releases:
  - step0-b0-full         ("Step 0: B0_full Baseline")
  - step1-branch-a        ("Step 1: Branch A Spotting")
  - step2-branch-b-stage1 ("Step 2: Branch B Stage 1")
  - step2-branch-b        ("Step 2: Branch B Captioning")
  - step3-cross-dvc       ("Step 3: Cross DVC 3x3")

Usage (local PowerShell or Colab/Kaggle):
    $env:GITHUB_TOKEN="ghp_..."
    python e2e-spot/scripts/reorganize_github_releases.py
"""
import os
import tempfile
import requests

GH_REPO_ID = os.environ.get("GH_TARGET_REPO", "Uyen211/SoccerNet-DeLTA-E2ESpot-Models")
OLD_RELEASE_TAG = "checkpoints"

RELEASE_GROUPS = [
    ("step0_b0_full__", "step0-b0-full", "Step 0: B0_full Baseline"),
    ("step1_branch_a_spotting__runs__", "step1-branch-a", "Step 1: Branch A Spotting"),
    ("step1_branch_a_spotting__", "step1-branch-a", "Step 1: Branch A Spotting"),
    ("step2_branch_b_captioning__stage1_cache__", "step2-branch-b-stage1", "Step 2: Branch B Stage 1"),
    ("step2_branch_b_captioning__runs__", "step2-branch-b", "Step 2: Branch B Captioning"),
    ("step2_branch_b_captioning__", "step2-branch-b", "Step 2: Branch B Captioning"),
    ("step3_cross_dvc_3x3__", "step3-cross-dvc", "Step 3: Cross DVC 3x3"),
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


def resolve_target(old_asset_name: str):
    for prefix, tag, title in RELEASE_GROUPS:
        if old_asset_name.startswith(prefix):
            return tag, title, old_asset_name[len(prefix):]
    return "misc-checkpoints", "Misc Checkpoints", old_asset_name


def get_or_create_release(repo_id: str, tag: str, title: str, headers: dict) -> dict:
    r = requests.get(f"https://api.github.com/repos/{repo_id}/releases/tags/{tag}", headers=headers, timeout=30)
    if r.status_code == 200:
        return r.json()
    if r.status_code == 404:
        r2 = requests.post(
            f"https://api.github.com/repos/{repo_id}/releases",
            headers=headers,
            json={
                "tag_name": tag,
                "name": title,
                "body": f"Automated checkpoints for {title}.",
                "draft": False,
                "prerelease": False,
            },
            timeout=30,
        )
        r2.raise_for_status()
        return r2.json()
    r.raise_for_status()
    return {}


def main():
    token = get_secret("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("Missing GITHUB_TOKEN! Set env GITHUB_TOKEN or Kaggle/Colab Secret GITHUB_TOKEN.")

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }

    r_old = requests.get(f"https://api.github.com/repos/{GH_REPO_ID}/releases/tags/{OLD_RELEASE_TAG}", headers=headers, timeout=30)
    if r_old.status_code == 404:
        print(f"[INFO] Release '{OLD_RELEASE_TAG}' not found (already cleaned up).")
        return
    r_old.raise_for_status()
    old_rel = r_old.json()
    old_rel_id = old_rel["id"]

    # List all assets in old release
    assets = []
    page = 1
    while True:
        ra = requests.get(
            f"https://api.github.com/repos/{GH_REPO_ID}/releases/{old_rel_id}/assets?per_page=100&page={page}",
            headers=headers,
            timeout=30,
        )
        ra.raise_for_status()
        batch = ra.json()
        if not batch:
            break
        assets.extend(batch)
        if len(batch) < 100:
            break
        page += 1

    print(f"[INFO] Found {len(assets)} assets in '{OLD_RELEASE_TAG}'. Reorganizing...")
    target_releases = {}
    target_assets_cache = {}

    with tempfile.TemporaryDirectory(prefix="reorg_gh_") as tmpdir:
        for idx, asset in enumerate(assets, 1):
            old_name = asset["name"]
            tag, title, new_name = resolve_target(old_name)
            if tag not in target_releases:
                rel = get_or_create_release(GH_REPO_ID, tag, title, headers)
                target_releases[tag] = rel
                target_assets_cache[tag] = {a["name"]: a for a in rel.get("assets", [])}

            rel = target_releases[tag]
            existing = target_assets_cache[tag]
            size_mb = asset["size"] / (1024 * 1024)
            print(f"[{idx}/{len(assets)}] {old_name} ({size_mb:.2f} MB) -> {tag}/{new_name}")

            # Download from old release
            local_p = os.path.join(tmpdir, new_name)
            dl_headers = {"Authorization": f"Bearer {token}", "Accept": "application/octet-stream"}
            with requests.get(asset["url"], headers=dl_headers, stream=True, timeout=600) as dl_r:
                dl_r.raise_for_status()
                with open(local_p, "wb") as f:
                    for chunk in dl_r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

            # Delete if already exists in target release
            if new_name in existing:
                requests.delete(
                    f"https://api.github.com/repos/{GH_REPO_ID}/releases/assets/{existing[new_name]['id']}",
                    headers=headers,
                    timeout=30,
                )

            # Upload to target release
            upload_url = rel["upload_url"].split("{")[0]
            up_headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
                "Accept": "application/vnd.github+json",
            }
            with open(local_p, "rb") as f:
                up_r = requests.post(f"{upload_url}?name={new_name}", headers=up_headers, data=f, timeout=600)
            up_r.raise_for_status()
            existing[new_name] = up_r.json()
            os.remove(local_p)

            # Delete old asset
            del_r = requests.delete(
                f"https://api.github.com/repos/{GH_REPO_ID}/releases/assets/{asset['id']}",
                headers=headers,
                timeout=30,
            )
            if del_r.status_code not in (200, 204, 404):
                del_r.raise_for_status()

    # Delete empty old release & tag
    requests.delete(f"https://api.github.com/repos/{GH_REPO_ID}/releases/{old_rel_id}", headers=headers, timeout=30)
    requests.delete(f"https://api.github.com/repos/{GH_REPO_ID}/git/refs/tags/{OLD_RELEASE_TAG}", headers=headers, timeout=30)
    print(f"[DONE] Reorganized {len(assets)} assets into {len(target_releases)} clean Releases and removed '{OLD_RELEASE_TAG}'.")


if __name__ == "__main__":
    main()
