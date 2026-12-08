def admit(batch):
    used=[0]*len(batch['capacity']); accepted=[]
    for routes in batch['routes']:
        row=[]
        for expert,weight in routes:
            if used[expert]<batch['capacity'][expert]:
                used[expert]+=1; row.append((expert,weight))
        accepted.append(row)
    return accepted,used
