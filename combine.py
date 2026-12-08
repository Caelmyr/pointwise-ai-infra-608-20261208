from array import array
def combine(batch,accepted,values):
    n=len(batch['x']); d=batch['dim']; out=array('q'); den=array('q'); bypass=0
    for i,row in enumerate(accepted):
        if not row:
            out.extend(batch['x'][i]); den.append(1); bypass+=1
        else:
            den.append(sum(w for _,w in row))
            out.extend(sum(w*values[i][k][j] for k,(_,w) in enumerate(row)) for j in range(d))
    return out,den,bypass
