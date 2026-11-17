import os
import zipfile

def extract_zip(zip_path, extract_to):
    abs_extract_to = os.path.abspath(extract_to)
    target_dir = '\\\\?\\' + abs_extract_to if os.name == 'nt' and not abs_extract_to.startswith('\\\\?\\') else abs_extract_to
    os.makedirs(target_dir, exist_ok=True)
    
    print(f"📦 Đang giải nén: {os.path.basename(zip_path)}")
    print(f"   -> Đích đến: {abs_extract_to}")
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        total = len(z.infolist())
        for member in z.infolist():
            filename = member.filename.replace('/', os.sep)
            target_path = os.path.join(target_dir, filename)
            if member.is_dir():
                os.makedirs(target_path, exist_ok=True)
            else:
                parent = os.path.dirname(target_path)
                os.makedirs(parent, exist_ok=True)
                with z.open(member) as source, open(target_path, 'wb') as target:
                    target.write(source.read())
    print(f"   ✅ Hoàn tất! Đã giải nén {total} mục.\n")

if __name__ == '__main__':
    dirs_to_process = [
        r"D:\Study\AI\VNU-Lab\SoccerCommentator\Temporally_Aware_Pooling\result\SoccerNet_DVC_baidu-NetVlad-scratch_Full_Submission\submissions",
        r"D:\Study\AI\VNU-Lab\SoccerCommentator\Temporally_Aware_Pooling\result\SoccerNet_DVC_Submission_and_Results\submissions"
    ]
    
    zips = [
        "results_dense_captioning_test.zip",
        "results_spotting_test.zip"
    ]
    
    for base_dir in dirs_to_process:
        if not os.path.exists(base_dir):
            continue
        print(f"\n📂 Thư mục: {base_dir}")
        for z_name in zips:
            z_file = os.path.join(base_dir, z_name)
            folder_name = os.path.splitext(z_name)[0]
            out_folder = os.path.join(base_dir, folder_name)
            if os.path.exists(z_file):
                extract_zip(z_file, out_folder)

