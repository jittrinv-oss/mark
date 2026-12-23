"""Snapshot drill-down for the existing four-quadrant inspection scores."""
import tkinter as tk
from tkinter import ttk
import cv2


def image_point(panel, x, y):
    photo = panel._photo
    if photo is None or panel.img is None:
        return None
    pw, ph = photo.width(), photo.height()
    left = panel.cv.winfo_width() // 2 - pw / 2
    top = panel.cv.winfo_height() // 2 - ph / 2
    if not (left <= x < left + pw and top <= y < top + ph):
        return None
    h, w = panel.img.shape[:2]
    return (x-left)*w/pw, (y-top)*h/ph


def hit_element(elements, point):
    if point is None:
        return None
    px, py = point
    hits = []
    for e in elements:
        x, y = e['x'] + e.get('dx', 0), e['y'] + e.get('dy', 0)
        if x <= px < x+e['w'] and y <= py < y+e['h']:
            hits.append(e)
    return min(hits, key=lambda e:e['w']*e['h']) if hits else None


def open_detail(app, element):
    result = app._sharp_last
    if not result:
        return
    win = tk.Toplevel(app)
    win.title('คะแนน 4 ส่วน - ID ' + str(element['id']))
    win.geometry('760x720')
    win.minsize(640, 680)
    footer = ttk.Frame(win, padding=(12, 10))
    footer.pack(side='bottom', fill='x')
    ttk.Button(footer, text='Close', command=win.destroy, padding=(24, 8)).pack()
    ttk.Label(win, text=f"ID {element['id']}   {element.get('status', '')}", font=('',14,'bold')).pack(pady=8)
    threshold = result['report'].get('quadrant_min_score', .8)
    ttk.Label(win, text=f'Each quadrant must score >= {threshold:.0%} | scores from this inspection').pack()
    ttk.Label(win, text=element.get('note', ''), wraplength=700, justify='left').pack(fill='x', padx=18, pady=(6,0))
    body = ttk.Frame(win)
    body.pack(fill='both', expand=True, padx=12, pady=10)
    source = result.get('display')
    if source is None:
        source = result.get('aligned')
    x, y = int(element['x']+element.get('dx',0)), int(element['y']+element.get('dy',0))
    w, h = int(element['w']), int(element['h'])
    if source is not None and w > 0 and h > 0:
        # Preserve the exact character bounds, including any area outside the image.
        import numpy as np
        crop = np.full((h,w,3),255,dtype=np.uint8)
        ih, iw = source.shape[:2]
        x0,y0,x1,y1=max(0,x),max(0,y),min(iw,x+w),min(ih,y+h)
        if x1>x0 and y1>y0:
            part=source[y0:y1,x0:x1]
            if part.ndim==2: part=cv2.cvtColor(part,cv2.COLOR_GRAY2BGR)
            crop[y0-y:y1-y,x0-x:x1-x]=part
        scale=min(380/w,300/h)
        size=(max(2,round(w*scale)),max(2,round(h*scale)))
        zoom=cv2.resize(crop,size,interpolation=cv2.INTER_NEAREST)
        # Same integer split used by quadrant_scores, including odd dimensions.
        sx,sy=round((w//2)*size[0]/w),round((h//2)*size[1]/h)
        cv2.line(zoom,(sx,0),(sx,size[1]-1),(200,80,0),1)
        cv2.line(zoom,(0,sy),(size[0]-1,sy),(200,80,0),1)
        ok, buf = cv2.imencode(".ppm", zoom)
        photo=tk.PhotoImage(master=win, data=buf.tobytes())
        label=ttk.Label(body,image=photo)
        label.image=photo
        label.pack(pady=8)
    grid=ttk.Frame(body)
    grid.pack(pady=8)
    scores={q['name']:q for q in element.get('quadrants',[])}
    for i,name in enumerate(('TL','TR','BL','BR')):
        position = ('ซ้ายบน', 'ขวาบน', 'ซ้ายล่าง', 'ขวาล่าง')[i]
        q=scores.get(name,{})
        score=q.get('score')
        text='N/A - no measured score' if score is None else f"{score:.1%}  {'PASS' if score >= threshold else 'FAIL'}"
        pixels='' if score is None else f"\nInk matched: {q.get('matched_pixels',0)} / {q.get('expected_pixels',0)}"
        tk.Label(grid,text=f'{position} / {name} (25% area)\n{text}{pixels}',width=30,height=4,
                 bg='#eeeeee' if score is None else '#d8f2dc' if score>=threshold else '#ffd9d9',
                 relief='solid',borderwidth=1).grid(row=i//2,column=i%2,padx=3,pady=3)
    if not scores:
        ttk.Label(body,text='No quadrant measurements for this element (skipped or unavailable).').pack()


def bind_details(app):
    def click(event):
        result=app._sharp_last
        if result is None or app.report is not result['report']:
            return
        e=hit_element(result['report'].get('elements',[]),image_point(app.pn_result,event.x,event.y))
        if e is not None: open_detail(app,e)
    def table(event):
        result=app._sharp_last
        row=app.tree.identify_row(event.y)
        if result is None or not row: return
        values=app.tree.item(row,'values')
        if not values: return
        e=next((e for e in result['report'].get('elements',[]) if str(e['id'])==str(values[0])),None)
        if e is not None: open_detail(app,e)
    app.pn_result.cv.bind('<Button-1>',click,add='+')
    app.pn_result.cv.configure(cursor='hand2')
    app.tree.bind('<Double-1>',table,add='+')
