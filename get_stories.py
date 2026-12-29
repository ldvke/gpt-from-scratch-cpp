# Downloads the TinyStories validation file and cleans it into stories.txt
import sys
import urllib.request

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"

if len(sys.argv) > 1:
    raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
else:
    print("downloading...")
    raw = urllib.request.urlopen(URL).read().decode("utf-8", errors="replace")

text = raw.replace("<|endoftext|>", "\n")          # blank line between stories
swaps = {"“": '"', "”": '"', "‘": "'", "’": "'", "´": "'",
         "–": "-", "—": "-", "…": "..."}
for old, new in swaps.items():
    text = text.replace(old, new)
text = text.lower()

keep = set("abcdefghijklmnopqrstuvwxyz0123456789 \n.,!?'\"-:;")
text = "".join(c for c in text if c in keep)       # emoji, accents, < | > go
while "\n\n\n" in text:
    text = text.replace("\n\n\n", "\n\n")

open("stories.txt", "w", encoding="ascii").write(text)
print(f"{len(text):,} characters, {len(set(text))} different")