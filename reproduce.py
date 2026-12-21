"""One-command CPU replay. Keep the archive layout intact."""
from pathlib import Path
import hashlib,subprocess,sys
root=Path(__file__).resolve().parent
if __name__=='__main__':
    for line in (root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
        digest,file=line.split('  ',1)
        if hashlib.sha256((root/file).read_bytes()).hexdigest()!=digest:
            raise ValueError("File changed: "+file)
    print("All checksums verified.",flush=True)
    if not (root/'evaluation/tests.json.gz').exists():
        subprocess.run([sys.executable,'-B','evaluation/bench.py'],cwd=root,check=True)
    import gzip
    assert hashlib.sha256(gzip.decompress((root/'evaluation/tests.json.gz').read_bytes())).hexdigest()=='fd4c203b1e0eabf05e397232af27248c6be42b8ad0b6c860fd1ac5f848ee3cb6'
    for script,args in [('original/replay.py',[])]+[('evaluation/grade.py',[name]) for name in ('local15','cloud7') if (root/name).is_dir()]:
        print(script,*args,flush=True)
        subprocess.run([sys.executable,'-X','utf8','-B',script]+args,cwd=root,check=True)
    print('Reviewed report diagnostics',flush=True)
    subprocess.run([sys.executable,'-X','utf8','-B','audit.py'],cwd=root,check=True)

    subprocess.run([sys.executable,'-X','utf8','-B','extra/score_extra.py'],cwd=root,check=True)

    subprocess.run([sys.executable,'-X','utf8','-B','extra/edits.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','extra/code_pairs.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','extra/gaps.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','extra/relative.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/score.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/crosscheck.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/probes.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/secondary.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/maps.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/failure.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/score_dft.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/lowscore.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/lowcheck.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/recovery.py'],cwd=root,check=True)
    subprocess.run([sys.executable,'-X','utf8','-B','transfer/dose.py'],cwd=root,check=True)
