import os

base = "data/raw_pcaps"

for folder in os.listdir(base):
    path = os.path.join(base, folder)
    files = os.listdir(path)
    
    print(folder, "->", len(files), "files")