import ctypes as C
from pathlib import Path
from admission import admit
from combine import combine
_LIB=C.CDLL(str(Path(__file__).with_name('libexperts.so')))
_LIB.expert.argtypes=[C.c_int,C.POINTER(C.c_int32),C.POINTER(C.c_int32),C.POINTER(C.c_int32),C.POINTER(C.c_int64)]
def run(batch):
    accepted,used=admit(batch); d=batch['dim']; values=[]
    for i,row in enumerate(accepted):
        vals=[]
        for e,w in row:
            x=(C.c_int32*d)(*batch['x'][i]); g=(C.c_int32*d)(*batch['gain'][e]); b=(C.c_int32*d)(*batch['bias'][e]); y=(C.c_int64*d)()
            _LIB.expert(d,x,g,b,y); vals.append(list(y))
        values.append(vals)
    out,den,bypass=combine(batch,accepted,values)
    return out,den,{'used':used,'bypass':bypass,'evaluations':sum(used)}
