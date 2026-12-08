import ctypes as C
from array import array
from pathlib import Path

_LIB=C.CDLL(str(Path(__file__).with_name('libexperts.so')))
_LIB.expert.argtypes=[C.c_int,C.POINTER(C.c_int32),C.POINTER(C.c_int32),C.POINTER(C.c_int32),C.POINTER(C.c_int64)]
_LIB.replay.argtypes=[
    C.c_int,C.c_int,C.c_int,
    C.POINTER(C.c_int32),C.POINTER(C.c_int32),C.POINTER(C.c_int32),C.POINTER(C.c_int32),
    C.POINTER(C.c_int32),C.POINTER(C.c_int32),C.POINTER(C.c_int32),
    C.POINTER(C.c_int64),C.POINTER(C.c_int64),C.POINTER(C.c_int64),C.POINTER(C.c_int64),
]
_LIB.replay.restype=C.c_int

_EMPTY_I32=(C.c_int32*0)()
_EMPTY_I64=(C.c_int64*0)()

def _view32(a):
    # zero-copy ctypes view over the owning array('i')
    return (C.c_int32*len(a)).from_buffer(a) if len(a) else _EMPTY_I32

def _view64(a):
    # zero-copy ctypes view over the owning array('q')
    return (C.c_int64*len(a)).from_buffer(a) if len(a) else _EMPTY_I64

def _flatten(rows, width):
    # Preallocated compact buffer filled in source order; one allocation,
    # no repeated resizing of the typed array.
    a=array('i',[0])*(len(rows)*width)
    o=0
    for row in rows:
        a[o:o+width]=array('i',row)
        o+=width
    return a

def run(batch):
    d=batch['dim']; e=len(batch['capacity']); n=len(batch['x'])
    # Python/C data conversion of the validated model and inputs. The typed
    # arrays own compact storage; no per-expert ctypes structs are built.
    x=_flatten(batch['x'],d)
    gain=_flatten(batch['gain'],d)
    bias=_flatten(batch['bias'],d)
    cap=array('i',batch['capacity'])
    total=sum(len(r) for r in batch['routes'])
    p_expert=array('i',[0])*total
    p_weight=array('i',[0])*total
    p_off=array('i',[0])*(n+1)
    k=0
    for i,routes in enumerate(batch['routes']):
        for expert,weight in routes:
            p_expert[k]=expert
            p_weight[k]=weight
            k+=1
        p_off[i+1]=k
    # Fresh owning result arrays for this call; retained results from earlier
    # calls are independent storage and stay untouched.
    out=array('q',[0])*(n*d)
    den=array('q',[0])*n
    used=array('q',[0])*e
    stats=array('q',[0,0])
    rc=_LIB.replay(
        n,d,e,
        _view32(x),_view32(gain),_view32(bias),_view32(cap),
        _view32(p_expert),_view32(p_weight),_view32(p_off),
        _view64(out),_view64(den),_view64(used),_view64(stats))
    if rc!=0:
        raise MemoryError('native replay failed')
    return out,den,{'used':list(used),'bypass':stats[0],'evaluations':stats[1]}
