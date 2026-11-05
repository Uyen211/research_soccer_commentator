import os
import json
import subprocess
import sys
import time

if sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

def main():
    # 1. Doc token tu src/.env
    env_file = os.path.join(os.path.dirname(__file__), ".env")
    token = None
    if os.path.exists(env_file):
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                if "KAGGLE_API_TOKEN=" in line:
                    token = line.split("KAGGLE_API_TOKEN=")[-1].strip().strip("'\"")
                    break

    if not token:
        token = "KGAT_91a312910ce3fd89ebb785cfea1548b6"

    os.environ["KAGGLE_API_TOKEN"] = token
    print("[1/4] Loaded KAGGLE_API_TOKEN.")

    # Luu token vao ~/.kaggle/access_token
    user_home = os.path.expanduser("~")
    kaggle_dir = os.path.join(user_home, ".kaggle")
    os.makedirs(kaggle_dir, exist_ok=True)
    token_path = os.path.join(kaggle_dir, "access_token")
    try:
        with open(token_path, "w", encoding="utf-8") as f:
            f.write(token.strip())
        print(f"[OK] Saved access_token to {token_path}")
    except Exception as e:
        print(f"[Info] Cannot write token file: {e}")

    # 2. Kiem tra ket noi Kaggle API
    print("[2/4] Checking Kaggle API connection...")
    res = subprocess.run(["kaggle", "kernels", "list", "--mine", "--page-size", "5"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(res.stdout)
    if res.stderr:
        print("STDERR:", res.stderr)

    username = None
    lines = res.stdout.strip().splitlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) > 0 and "/" in parts[0] and not parts[0].startswith("-") and parts[0] != "ref":
            username = parts[0].split("/")[0]
            break

    if not username:
        # Thu lay tu whoami
        try:
            who = subprocess.run(["kaggle", "auth", "whoami"], capture_output=True, text=True, encoding="utf-8", errors="replace")
            print("Whoami output:", who.stdout)
            for line in who.stdout.splitlines():
                if "username" in line.lower() or ":" in line:
                    username = line.split(":")[-1].strip()
                    break
        except Exception:
            pass

    meta_file = os.path.join(os.path.dirname(__file__), "kernel-metadata.json")
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if username:
        print(f"[OK] Detected Kaggle Username: {username}")
        meta["id"] = f"{username}/soccernet-v2-eda"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"[OK] Updated kernel-metadata.json with ID: {meta['id']}")
    else:
        print(f"[Notice] Current ID in metadata: {meta.get('id')}")

    # 3. Day notebook len Kaggle
    print("[3/4] Pushing notebook to Kaggle (kaggle kernels push)...")
    push_res = subprocess.run(["kaggle", "kernels", "push", "-p", os.path.dirname(__file__)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(push_res.stdout)
    if push_res.stderr:
        print("[Push Error]:", push_res.stderr)

    if push_res.returncode == 0 and "successfully pushed" in push_res.stdout.lower():
        print("[4/4] Successfully pushed to Kaggle!")
        kernel_id = meta.get("id")
        print(f"Status check command: kaggle kernels status {kernel_id}")
    else:
        print("[Push failed or returned warning]")

if __name__ == "__main__":
    main()
