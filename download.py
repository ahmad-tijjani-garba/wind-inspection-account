"""Download the public datasets with checksums.  python download.py ROOT [towie kelmarsh penmanshiel edp care]
About 21 GB in total; finished files are skipped. Files go to ROOT/data/raw/."""
import csv, hashlib, io, os, shutil, sys, urllib.request, zipfile
H = os.path.dirname(os.path.abspath(__file__)); root, want = sys.argv[1], sys.argv[2:] or ["towie", "kelmarsh", "penmanshiel", "edp", "care"]

def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()

def edp_ok(p):
    """Mendeley builds this zip on request, so its members are checked instead of the archive."""
    S = {r["sha256"] for r in csv.DictReader(open(f"{H}/data/edp_members.tsv"), delimiter="\t")}
    with zipfile.ZipFile(p) as z: got = {hashlib.sha256(z.read(i)).hexdigest() for i in z.infolist() if not i.is_dir()}
    return S <= got

for r in csv.DictReader(open(f"{H}/data/files.tsv"), delimiter="\t"):
    if r["file"].split("/")[0] not in want: continue
    o = f"{root}/data/raw/{r['file']}"; ok = (lambda p: edp_ok(p)) if r["md5"] == "-" else (lambda p: md5(p) == r["md5"])
    if os.path.exists(o) and ok(o): print("have", r["file"]); continue
    os.makedirs(os.path.dirname(o), exist_ok=True); q = urllib.request.Request(r["url"], headers={"User-Agent": "python"})
    with urllib.request.urlopen(q, timeout=120) as u, open(o + ".part", "wb") as f: shutil.copyfileobj(u, f, 1 << 20)
    if not ok(o + ".part"): sys.exit(f"checksum failed: {r['file']} (delete the .part file and try again)")
    os.replace(o + ".part", o); print("OK", r["file"], flush=True)
