import os
import shutil

src = "/home/cyber-nakama/00 Kaeda Hisaab/Monetized/PalanamTech/RAKSHAK/data/UCF_Crime/NormalVideos/"
dst = "/home/cyber-nakama/00 Kaeda Hisaab/Monetized/PalanamTech/RAKSHAK/data/safe/"

files = os.listdir(src)
total = len(files)
print(f"Moving {total} files...")

for i, f in enumerate(files):
    shutil.move(os.path.join(src, f), os.path.join(dst, f))
    if i % 10000 == 0:
        print(f"  {i}/{total} ({i/total*100:.1f}%)")

print("Done!")
