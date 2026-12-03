import hashlib, json, os, shutil, subprocess, sys, tarfile, urllib.request
from pathlib import Path
from ingest import convert, safe_name
root=Path.cwd()
lane=sys.argv[1]
for v,s,d,name in json.loads((root/"manifest.json").read_text()):
    if s!=lane:
        continue
    p=root/name
    assert safe_name(p)==(s,d)
    key=s+"-"+d
    url="https://data.binance.vision/data/futures/um/monthly/aggTrades/"+s+"/"+name
    for suffix in [".CHECKSUM",""]:
        subprocess.run(["curl","--fail","--location","--silent","--show-error","--retry","4","--output",str(p)+suffix,url+suffix],check=True)
    target=root/"output"/key
    convert(v,s,d,p,target)
    completed=target/v/s
    with tarfile.open(key+".tar","w") as archive:
        for item in completed.iterdir():
            archive.add(item,arcname=item.name)
    subprocess.run(["gh","release","upload","public-seconds",key+".tar"],check=True)
    p.unlink()
    Path(key+".tar").unlink()
    shutil.rmtree(target)
