#!/usr/bin/env python3
"""Check one DRIAMS laboratory on this machine against the published archive, and repair it if it differs.

    python3 scripts/verify_driams_site.py --site C --data ~/data/driams --out ~/cache

Why: the copy on this machine was unpacked from an archive whose MD5 was never compared with the published one, or was found
to differ. The script downloads DRIAMS_<site>.tar.gz from the public record (Zenodo 5640517, the mirror of the Dryad
dataset doi:10.5061/dryad.bzkh1899q), compares its MD5 with the value published there, unpacks the two folders the
study reads (id/ and binned_6000/) into a scratch folder and compares them file by file with the copy in --data.
  identical : nothing is changed; the result is written to <out>/driams_<site>_verification.json
  different : the copy in --data is moved aside (DRIAMS-<site>.unverified_<time>) and the verified files take its place;
              the record lists what differed
  no result : the download failed or its MD5 is wrong; nothing is changed and the record says "not verified"
The archive and the scratch folder are deleted at the end. Needs about twice the archive's size of free disk for a while."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tarfile, time, urllib.request

RECORD = "https://zenodo.org/records/5640517/files"
MD5 = dict(A="ca32ee8893afd57f6e80f4d7f3a37cf1", B="86ef245c53b1a2cf547d04dee1dc79ea", C="b11fd90a8986bc679434ab9468759f9c", D="21483b6232da155edc324febe5208ee1")
AGENT = "rewire-clinic-verify/1 (academic research download of record 5640517%s)" % ("; " + os.environ["CONTACT"] if os.environ.get("CONTACT") else "")


def say(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def download(url, path, connections, limit_s):
    """Resumable download with the first tool that is there; False when none of them delivers the file in the time allowed."""
    t0 = time.time(); os.makedirs(os.path.dirname(path), exist_ok=True)
    tools = [["aria2c", "-c", "-x", str(connections), "-s", str(connections), "-k", "64M", "--file-allocation=none", "--max-tries=20", "--retry-wait=10", "--summary-interval=120",
              "--console-log-level=warn", "-U", AGENT, "-d", os.path.dirname(path), "-o", os.path.basename(path), url],
             ["wget", "-c", "--tries=20", "--waitretry=10", "--read-timeout=60", "-nv", "-U", AGENT, "-O", path, url],
             ["curl", "-L", "--fail", "--retry", "20", "--retry-delay", "10", "-C", "-", "-A", AGENT, "-o", path, url]]
    for cmd in tools:
        if not shutil.which(cmd[0]): continue
        say("downloading with", cmd[0], "...")
        try:
            r = subprocess.run(cmd, timeout=max(60, limit_s - (time.time() - t0)))
            if r.returncode == 0 and os.path.exists(path) and os.path.getsize(path) > 0: return True
            say(cmd[0], "ended with exit code", r.returncode)
        except subprocess.TimeoutExpired: say(cmd[0], "did not finish in the time allowed"); return False
    try:
        say("downloading with Python ..."); req = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
            while time.time() - t0 < limit_s:
                b = r.read(1 << 22)
                if not b: return True
                f.write(b)
        return False
    except Exception as e: say("download failed:", e); return False


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def digest(path):
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def tree(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files: p = os.path.join(d, f); out[os.path.relpath(p, root)] = p
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="C", choices=list("ABCD")); ap.add_argument("--data", required=True, help="folder that holds DRIAMS-A ... DRIAMS-D"); ap.add_argument("--out", required=True, help="folder for the record")
    ap.add_argument("--scratch", help="folder for the archive and the unpacked copy (default: <data>/../downloads/verify)"); ap.add_argument("--connections", type=int, default=8)
    ap.add_argument("--limit-min", type=float, default=90.0, help="give up on the download after this many minutes"); ap.add_argument("--url"); ap.add_argument("--md5"); ap.add_argument("--keep", action="store_true")
    a = ap.parse_args(); data = os.path.abspath(os.path.expanduser(a.data)); out = os.path.abspath(os.path.expanduser(a.out)); os.makedirs(out, exist_ok=True)
    scratch = os.path.abspath(os.path.expanduser(a.scratch or os.path.join(data, "..", "downloads", "verify"))); name = f"DRIAMS-{a.site}"; here = os.path.join(data, name)
    rec_path = os.path.join(out, f"driams_{a.site}_verification.json"); url = a.url or f"{RECORD}/DRIAMS_{a.site}.tar.gz?download=1"; want = (a.md5 or MD5[a.site]).lower()
    rec = dict(site=a.site, checked=time.strftime("%Y-%m-%d %H:%M"), source=url, published_md5=want, status="not verified", folder=here)
    def finish(status, **kw):
        rec.update(status=status, **kw); json.dump(rec, open(rec_path, "w"), indent=1); say(f"RESULT for site {a.site}: {status}" + ("; " + kw["note"] if kw.get("note") else "")); say("record:", rec_path)
        if not a.keep: shutil.rmtree(scratch, ignore_errors=True)
        return 0 if status in ("identical", "replaced") else 2
    if not os.path.isdir(here): return finish("not verified", note=f"{here} does not exist")
    free = shutil.disk_usage(os.path.dirname(scratch) if os.path.isdir(os.path.dirname(scratch)) else data).free / 2 ** 30
    say(f"site {a.site}: {len(tree(here))} files in {here}; {free:.0f} GB free; fetching {url}")
    arch = os.path.join(scratch, f"DRIAMS_{a.site}.tar.gz"); t0 = time.time()
    if not download(url, arch, a.connections, 60 * a.limit_min): return finish("not verified", note="the archive could not be downloaded; the copy on this machine is unchanged")
    size = os.path.getsize(arch); say(f"downloaded {size / 2 ** 30:.2f} GiB in {(time.time() - t0) / 60:.1f} min; computing its MD5"); got = md5_of(arch); rec.update(downloaded_md5=got, downloaded_bytes=size)
    if got != want: return finish("not verified", note=f"the downloaded archive has MD5 {got}, the record publishes {want}; the copy on this machine is unchanged")
    say("MD5 equals the published value; unpacking id/ and binned_6000/"); new_root = os.path.join(scratch, "unpacked"); shutil.rmtree(new_root, ignore_errors=True); os.makedirs(new_root)
    keep = lambda n: "/id/" in "/" + n or "/binned_6000/" in "/" + n
    with tarfile.open(arch, "r|gz", bufsize=1 << 20) as t:
        for m in t:
            if m.isfile() and keep(m.name) and not os.path.isabs(m.name) and ".." not in m.name.split("/"):
                dst = os.path.join(new_root, m.name); os.makedirs(os.path.dirname(dst), exist_ok=True)
                with t.extractfile(m) as src, open(dst, "wb") as f: shutil.copyfileobj(src, f, 1 << 20)
    tops = [d for d in os.listdir(new_root) if os.path.isdir(os.path.join(new_root, d))]
    if len(tops) != 1: return finish("not verified", note=f"unexpected layout inside the archive: {tops}")
    new = os.path.join(new_root, tops[0]); A = tree(here); B = tree(new); say(f"comparing {len(A)} files here with {len(B)} verified files")
    only_here = sorted(set(A) - set(B)); only_new = sorted(set(B) - set(A)); differ = sorted(k for k in set(A) & set(B) if os.path.getsize(A[k]) != os.path.getsize(B[k]) or digest(A[k]) != digest(B[k]))
    rec.update(files_here=len(A), files_verified=len(B), same=len(set(A) & set(B)) - len(differ), differing=len(differ), only_here=len(only_here), only_in_archive=len(only_new),
               differing_examples=differ[:40], only_here_examples=only_here[:40], only_in_archive_examples=only_new[:40])
    if not differ and not only_here and not only_new:
        return finish("identical", note=f"all {len(A)} files of id/ and binned_6000/ equal the files of the archive with the published MD5")
    aside = f"{here}.unverified_{time.strftime('%Y%m%d_%H%M')}"; os.rename(here, aside); shutil.move(new, here); rec["old_copy_moved_to"] = aside
    return finish("replaced", note=f"{len(differ)} files differed, {len(only_here)} existed only here, {len(only_new)} only in the archive; the verified files are now in {here}, the old copy is in {aside}")


if __name__ == "__main__": sys.exit(main())
