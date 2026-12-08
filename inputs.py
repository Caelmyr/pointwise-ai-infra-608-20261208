import json,random
def load(path):
    b=json.load(open(path))
    if 'seed' in b:
        r=random.Random(b['seed']); n=b['n']; d=b['dim']; e=b['experts']
        b={'dim':d,'capacity':[n//5]*e,'x':[[r.randrange(-100,101) for _ in range(d)] for _ in range(n)],'gain':[[r.randrange(-8,9) for _ in range(d)] for _ in range(e)],'bias':[[r.randrange(-20,21) for _ in range(d)] for _ in range(e)],'routes':[[[i%e,1+i%19],[(i+1)%e,2+i%13]] for i in range(n)]}
    d=b['dim']; e=len(b['capacity']); n=len(b['x'])
    assert 1<=d<=64 and 1<=e<=64 and len(b['routes'])==n
    assert all(type(v)==int and 0<=v<=1000000 for v in b['capacity'])
    for name in ('gain','bias'):
        assert len(b[name])==e
    for rows in (b['x'],b['gain'],b['bias']):
        assert all(len(row)==d and all(type(v)==int and -32768<=v<=32767 for v in row) for row in rows)
    for row in b['routes']:
        assert len(row)<=2 and len({v[0] for v in row})==len(row)
        assert all(len(v)==2 and type(v[0])==int and 0<=v[0]<e and type(v[1])==int and 1<=v[1]<=1000 for v in row)
    return b
