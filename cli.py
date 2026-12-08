import argparse,hashlib,json,resource,statistics,time
from inputs import load
from pipeline import run
def fingerprint(result):
    out,den,stats=result
    return {'sha256':hashlib.sha256(out.tobytes()+den.tobytes()).hexdigest(),**stats}
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','bench']);p.add_argument('files',nargs='+');a=p.parse_args()
    for path in a.files:
        batch=load(path)
        if a.mode=='run':
            out,den,stats=run(batch); print(json.dumps({'numerators':list(out),'denominators':list(den),**stats}))
        else:
            rounds=[]; fingerprints=[]
            for _ in range(3):
                for _ in range(3): fingerprint(run(batch))
                times=[]
                for _ in range(9):
                    t=time.perf_counter(); fp=fingerprint(run(batch)); times.append(time.perf_counter()-t); fingerprints.append(fp)
                rounds.append(statistics.median(times))
            assert all(f==fingerprints[0] for f in fingerprints)
            print(json.dumps({'medians':rounds,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**fingerprints[0]}))
if __name__=='__main__':main()
