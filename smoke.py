import json,ctypes as C
from pathlib import Path
from admission import admit
from pipeline import run,_LIB
from combine import combine
b=json.loads((Path(__file__).parent/'fixtures/overflow.json').read_text())
a,u=admit(b);assert u==[1,2,0] and a[1]==[(1,1)] and a[2]==[]
x=(C.c_int32*2)(2,-1);g=(C.c_int32*2)(2,-1);bias=(C.c_int32*2)(1,0);y=(C.c_int64*2)();_LIB.expert(2,x,g,bias,y);assert list(y)==[5,1]
o,d,s=run(b);assert list(o)==[28,-1,9,9,5,6,7,8] and list(d)==[5,1,1,1] and s['bypass']==2
saved=list(o);run({**b,'capacity':[0,0,0]});assert list(o)==saved
assert list(run(b)[0])==saved
print('admission, native expert, collection and repeated API: pass')
