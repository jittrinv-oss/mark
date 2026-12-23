"""Group overlapping Master components without proximity-merging text rows."""
def group_overlapping(elements, text_height):
    parents=list(range(len(elements)))
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    def bounds(indices):
        boxes=[elements[i] for i in indices]
        return (min(e['x'] for e in boxes),min(e['y'] for e in boxes),
                max(e['x']+e['w'] for e in boxes),max(e['y']+e['h'] for e in boxes))
    # Positive two-dimensional overlap only: adjacent letters/rows stay separate.
    for i,a in enumerate(elements):
        for j in range(i+1,len(elements)):
            b=elements[j]
            iw=min(a['x']+a['w'],b['x']+b['w'])-max(a['x'],b['x'])
            ih=min(a['y']+a['h'],b['y']+b['h'])-max(a['y'],b['y'])
            if iw<=0 or ih<=0 or iw*ih<max(4,.10*min(a['w']*a['h'],b['w']*b['h'])):
                continue
            ra,rb=find(i),find(j)
            if ra==rb:continue
            members=[k for k in range(len(elements)) if find(k) in (ra,rb)]
            x,y,x1,y1=bounds(members)
            # Fail conservatively rather than swallowing a whole layout/QR.
            if x1-x>6*text_height or y1-y>6*text_height:continue
            parents[rb]=ra
    groups={}
    for i in range(len(elements)):groups.setdefault(find(i),[]).append(i)
    output=[]
    for indices in groups.values():
        members=[elements[i] for i in indices]
        if len(members)==1:
            output.append(dict(members[0]));continue
        x,y,x1,y1=bounds(indices)
        item=dict(min(members,key=lambda e:e['id']))
        item.update(x=x,y=y,w=x1-x,h=y1-y,area=sum(e['area'] for e in members),
                    component_ids=[e['id'] for e in members],
                    component_seeds=[seed for e in members for seed in e.get('component_seeds',[])],
                    component_boxes=[[e[k] for k in ('x','y','w','h')] for e in members],
                    grouped=True,note='Grouped overlapping Master components')
        output.append(item)
    return sorted(output,key=lambda e:e['id'])
