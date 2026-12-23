"""Presentation-only desktop layout; all commands delegate to the existing app."""
import tkinter as tk
from tkinter import ttk
import cv2

BG = '#f3f6fc'
NAVY = '#102b4c'
BLUE = '#245bd6'
LINE = '#d6e2f4'
MUTED = '#627b9c'
WHITE = '#ffffff'
FONT = 'Tahoma'


def label(parent, text='', size=10, bold=False, bg=WHITE, fg=NAVY, **kwargs):
    return tk.Label(parent, text=text, bg=bg, fg=fg, font=(FONT, size, 'bold' if bold else 'normal'), **kwargs)


def button(parent, text, command, primary=False):
    bg=BLUE if primary else '#eaf0fb'
    fg=WHITE if primary else NAVY
    widget=tk.Button(parent,text=text,command=command,font=(FONT,9,'bold' if primary else 'normal'),
                     bg=bg,fg=fg,activebackground='#174bbb' if primary else '#edf3ff',
                     activeforeground=fg,relief='solid',bd=1,highlightthickness=0,
                     highlightbackground=BLUE if primary else LINE,highlightcolor=BLUE,
                     padx=12,pady=8,cursor='hand2')
    return widget


def card(parent, **kwargs):
    return tk.Frame(parent, bg=WHITE, highlightbackground=LINE, highlightthickness=1, **kwargs)


class ImageCard(tk.Frame):
    def __init__(self, parent, title, subtitle, tag=''):
        super().__init__(parent, bg=WHITE, highlightbackground=LINE, highlightthickness=1)
        self.img = self._photo = None
        self.title_var = tk.StringVar(value=title)
        head = tk.Frame(self, bg=WHITE)
        head.pack(fill='x', padx=12, pady=(10, 6))
        left = tk.Frame(head, bg=WHITE)
        left.pack(side='left', fill='x', expand=True)
        label(left, size=10, bold=True, textvariable=self.title_var, anchor='w').pack(fill='x')
        label(left, subtitle, size=8, fg=MUTED, anchor='w').pack(fill='x')
        self.badge = label(head, tag, size=8, bg='#edf3ff', fg=BLUE, padx=7, pady=3)
        self.badge.pack(side='right')
        self.footer = tk.Frame(self, bg=WHITE)
        self.footer.pack(side='bottom', fill='x', padx=10, pady=(7, 10))
        self.cv = tk.Canvas(self, bg='#edf2f9', highlightthickness=1, highlightbackground=LINE)
        self.cv.pack(fill='both', expand=True, padx=10)
        self.cv.bind('<Configure>', lambda event:self.redraw())

    def configure(self, cnf=None, **kwargs):
        if 'highlightthickness' in kwargs:
            kwargs['highlightthickness'] = 1
        return super().configure(cnf, **kwargs)
    config = configure

    def set(self, img):
        self.img = img
        self.redraw()

    def redraw(self):
        self.cv.delete('all')
        w,h = self.cv.winfo_width(), self.cv.winfo_height()
        self._photo = None
        if self.img is None:
            self.cv.create_text(w//2, h//2, text='ยังไม่มีภาพ', fill=MUTED, font=(FONT,11))
            return
        if w<2 or h<2:return
        ih,iw=self.img.shape[:2]
        scale=min((w-2)/iw,(h-2)/ih)
        if scale<=0:return
        resized=cv2.resize(self.img,(max(1,int(iw*scale)),max(1,int(ih*scale))),
                           interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
        ok,data=cv2.imencode('.ppm',resized)
        if ok:
            self._photo=tk.PhotoImage(master=self,data=data.tobytes())
            self.cv.create_image(w//2,h//2,image=self._photo,anchor='center')


def theme(app):
    st=ttk.Style(app)
    st.theme_use('clam')
    st.configure('.',font=(FONT,9),background=WHITE,foreground=NAVY)
    st.configure('TButton',font=(FONT,9),borderwidth=1,padding=(12,8),background=WHITE,foreground=NAVY,bordercolor=LINE,
                 lightcolor=WHITE,darkcolor=WHITE,relief='flat')
    st.map('TButton',background=[('disabled','#f4f6fa'),('pressed','#e3ecfb'),('active','#edf3ff'),('!disabled',WHITE)],foreground=[('disabled','#8a9ab0'),('!disabled',NAVY)],bordercolor=[('focus',BLUE),('!focus',LINE)])
    st.configure('Primary.TButton',background=BLUE,foreground=WHITE,bordercolor=BLUE,font=(FONT,9,'bold'))
    st.map('Primary.TButton',background=[('active','#174bbb'),('disabled','#bdcce5')],foreground=[('disabled','#f7f9ff'),('!disabled',WHITE)])
    st.configure('TEntry',font=(FONT,9),padding=7,fieldbackground='#f8faff',bordercolor=LINE)
    st.configure('TCombobox',font=(FONT,9),padding=6,fieldbackground=WHITE,bordercolor=LINE,arrowsize=13)
    st.configure('TSpinbox',padding=6,fieldbackground=WHITE,bordercolor=LINE)
    st.configure('TCheckbutton',font=(FONT,9),padding=3,background=WHITE)
    st.configure('TRadiobutton',font=(FONT,9),padding=3,background=WHITE)
    st.configure('Modern.TNotebook',background=BG,borderwidth=0,bordercolor=BG,lightcolor=BG,darkcolor=BG,tabmargins=(0,0,0,0))
    st.layout('Modern.TNotebook.Tab', [])
    st.configure('Modern.TNotebook.Tab',font=(FONT,9),borderwidth=0,padding=(20,12),background=WHITE,foreground=MUTED)
    st.map('Modern.TNotebook.Tab',background=[('selected',WHITE)],foreground=[('selected',BLUE)])
    st.configure('Treeview',font=(FONT,9),rowheight=38,fieldbackground=WHITE,background=WHITE,bordercolor=LINE)
    st.configure('Treeview.Heading',font=(FONT,9,'bold'),padding=(8,10),background='#f1f5fd',foreground=NAVY,relief='flat')
    st.map('Treeview',background=[('selected','#e6efff')],foreground=[('selected',NAVY)])


def install(app):
    camera_values=app.cam_box.cget('values')
    # Retain old widgets/callback owners; replace only visible controls and references.
    for child in app.winfo_children():
        if child.winfo_manager()=='pack':child.pack_forget()
    theme(app)
    app.configure(bg=BG)
    app.minsize(1280,800)
    app.title(app.title()+'  | UI 2.0')
    header=tk.Frame(app,bg=NAVY,height=58)
    header.pack(fill='x');header.pack_propagate(False)
    brand=tk.Frame(header,bg=NAVY)
    brand.pack(side='left',padx=28,pady=9)
    label(brand,'▣  MarkInspect  v8',13,True,bg=NAVY,fg=WHITE).pack(anchor='w')
    label(brand,'ระบบตรวจมาร์คกระจก · AATH',8,bg=NAVY,fg='#c9dcff').pack(anchor='w')
    label(header,'●  ระบบพร้อมใช้งาน',9,bg='#1d3b5b',fg='#b8f3d6',padx=12,pady=6).pack(side='right',padx=28)
    nav=tk.Frame(app,bg=WHITE,height=66)
    nav.pack(fill='x');nav.pack_propagate(False)
    nav_inner=tk.Frame(nav,bg=WHITE);nav_inner.pack(side='left',padx=24)
    button(nav,'\u0e1a\u0e31\u0e19\u0e17\u0e36\u0e01\u0e1c\u0e25',app.save_result).pack(side='right',padx=(6,16),pady=10)
    button(nav,'\u0e40\u0e1b\u0e34\u0e14\u0e42\u0e1f\u0e25\u0e40\u0e14\u0e2d\u0e23\u0e4c\u0e1c\u0e25',app.open_results).pack(side='right',pady=10)
    status_bar=tk.Frame(app,bg=BG)
    status_bar.pack(side='bottom',fill='x',padx=24,pady=(4,8))
    label(status_bar,textvariable=app.status,size=8,bg=BG,fg=MUTED,anchor='w',wraplength=1150).pack(side='left',fill='x',expand=True)
    label(status_bar,'MarkInspect | '+str(getattr(__import__('sharp_check'),'FINAL_VERSION','')),8,bg=BG,fg=MUTED).pack(side='right')
    nb=ttk.Notebook(app,style='Modern.TNotebook')
    nb.pack(fill='both',expand=True,padx=16,pady=(0,4))
    app.modern_notebook=nb
    pages=[]
    for title in ('ตรวจสอบ','กำหนดกรอบ Master','ตารางรายชิ้น','ตั้งค่า'):
        page=tk.Frame(nb,bg=BG)
        nb.add(page,text=title)
        pages.append(page)
    nav_buttons=[]
    for index,nav_page in enumerate(pages):
        title=nb.tab(nav_page,'text')
        cell=tk.Frame(nav_inner,bg=WHITE);cell.pack(side='left',padx=(0,10),pady=8)
        nav_button=tk.Button(cell,text=title,command=lambda i=index:nb.select(pages[i]),
                             bg='#eaf0fb',fg=NAVY,activebackground='#d6e4ff',activeforeground=NAVY,relief='solid',bd=1,font=(FONT,11,'bold'),padx=20,pady=9,cursor='hand2')
        nav_button.pack()
        underline=tk.Frame(cell,bg=WHITE,height=2);underline.pack(fill='x')
        nav_buttons.append((nav_button,underline))
    def heading(page,title,desc):
        row=tk.Frame(page,bg=BG);row.pack(fill='x',pady=(12,12))
        text=tk.Frame(row,bg=BG);text.pack(side='left',fill='x',expand=True)
        label(text,'—  INSPECTION WORKSPACE',8,True,bg=BG,fg=BLUE).pack(anchor='w')
        label(text,title,20,True,bg=BG).pack(anchor='w')
        label(text,desc,9,bg=BG,fg=MUTED).pack(anchor='w',pady=(3,0))
        button(row,'บันทึกผล',app.save_result).pack(side='right',padx=(6,0))
        button(row,'เปิดโฟลเดอร์ผล',app.open_results).pack(side='right')
    page=pages[0]
    files=card(page);files.pack(fill='x',pady=(8,10))
    files.columnconfigure(0,weight=1);files.columnconfigure(1,weight=1)
    for col,title,var,cmd,caption in ((0,'01  Master · ภาพต้นแบบ',app.master_path,app.pick_master,'PDF/ภาพ…'),
                                       (1,'02  Test · ภาพชิ้นงาน',app.test_path,app.pick_test,'เลือก…')):
        box=tk.Frame(files,bg=WHITE);box.grid(row=0,column=col,sticky='ew',padx=12,pady=10)
        label(box,title,9,True).pack(anchor='w',pady=(0,5))
        row=tk.Frame(box,bg=WHITE);row.pack(fill='x')
        ttk.Entry(row,textvariable=var,width=22).pack(side='left',fill='x',expand=True)
        button(row,caption,cmd).pack(side='left',padx=(6,0))
        if col==1:
            button(row,'Test จาก PDF',app.test_from_pdf).pack(side='left',padx=6)
            button(row,'▶  ตรวจสอบ',app.run_inspect,True).pack(side='left')
    cams=card(page);cams.pack(fill='x',pady=(0,10))
    label(cams,'▣  กล้อง',9,True).pack(side='left',padx=10)
    app.cam_box=ttk.Combobox(cams,textvariable=app.cam_choice,width=27,state='readonly',values=camera_values)
    app.cam_box.pack(side='left',padx=4,pady=7)
    for text,cmd in (('ค้นหากล้อง',app.scan_cameras),('เปิดกล้อง',app.toggle_camera),('จับภาพ+ตรวจ',app.cam_grab),('ถ่ายเป็น Master',app.capture_master)):
        b=button(cams,text,cmd)
        capture=cmd==app.cam_grab
        b.configure(bg=BLUE if capture else '#e8efff',fg=WHITE if capture else '#1748aa',
                    activebackground='#174bbb' if capture else '#d6e4ff',
                    activeforeground=WHITE if capture else '#1748aa',
                    font=(FONT,10,'bold'),relief='solid',bd=1,padx=14,pady=9)
        b.pack(side='left',padx=5,pady=6)
        if text=='เปิดกล้อง':app.btn_cam=b
    ttk.Checkbutton(cams,text='ตรวจอัตโนมัติ',variable=app.auto_run).pack(side='right',padx=10)
    images=tk.Frame(page,bg=BG);images.pack(fill='both',expand=True)
    images.rowconfigure(0,weight=1)
    for col in range(3):images.columnconfigure(col,weight=1,uniform='images')
    app.pn_master=ImageCard(images,'Master','ภาพต้นแบบ','REFERENCE')
    app.pn_test=ImageCard(images,'Test','ภาพชิ้นงาน','INPUT')
    app.pn_result=ImageCard(images,'ผลตรวจ','Inspection result','—')
    for col,panel in enumerate((app.pn_master,app.pn_test,app.pn_result)):
        panel.grid(row=0,column=col,sticky='nsew',padx=(0,10) if col<2 else 0)
    app.pn_result.badge.configure(font=(FONT,30,'bold'),fg=WHITE,bg='#627b9c',width=7,padx=14,pady=6)
    app.verdict=app.big_verdict=app.pn_result.badge
    button(app.pn_master.footer,'กำหนดกรอบ Master',lambda:nb.select(pages[1])).pack(side='right')
    label(app.pn_master.footer,'ภาพอ้างอิง',8,fg=MUTED).pack(side='left')
    button(app.pn_test.footer,'ครอบรูป Test',app.open_crop).pack(side='right')
    app.crop_lbl=label(app.pn_test.footer,'',8,fg=MUTED);app.crop_lbl.pack(side='left')
    ttk.Checkbutton(app.pn_result.footer,text='แสดงกรอบ OK',variable=app.show_ok,command=app.refresh_result).pack(side='left')
    label(app.pn_result.footer,'คลิกกรอบเพื่อดูคะแนน',8,fg=MUTED).pack(side='right')
    # Retain the summary callback target without displaying the old strip.
    app.summary=label(page,'',9)
    # Master editor: retain every existing operation and coordinate callback.
    page=pages[1]
    heading(page,'กำหนดกรอบ Master','ครอบต้นแบบหรือเลือกพื้นที่ที่ไม่ต้องนำมาคำนวณ')
    editor=card(page);editor.pack(fill='both',expand=True)
    label(editor,'ภาพ Master',11,True).pack(anchor='w',padx=14,pady=(12,5))
    tools=tk.Frame(editor,bg=WHITE);tools.pack(fill='x',padx=10,pady=7)
    ttk.Radiobutton(tools,text='โซนไม่ต้องตรวจ (IGNORE)',variable=app.draw_kind,value='ignore').pack(side='left')
    ttk.Radiobutton(tools,text='ครอบตัด Master',variable=app.draw_kind,value='crop').pack(side='left',padx=8)
    button(tools,'ใช้กรอบครอบตัด',app.apply_crop,True).pack(side='left',padx=4)
    button(tools,'Auto-zoom จาก Test',app.auto_crop_from_test).pack(side='left',padx=4)
    bottom=tk.Frame(editor,bg=WHITE);bottom.pack(side='bottom',fill='x',padx=12,pady=12)
    for text,cmd in (('คืนค่า Master',app.revert_crop),('ลบกรอบล่าสุด',app.undo_box),('ลบทั้งหมด',app.clear_box)):
        button(bottom,text,cmd).pack(side='left',padx=(0,6))
    app.cv_edit=tk.Canvas(editor,bg='#edf2f9',cursor='cross',highlightthickness=0)
    app.cv_edit.pack(fill='both',expand=True,padx=12,pady=4)
    for event,cmd in (('<ButtonPress-1>',app.on_down),('<B1-Motion>',app.on_move),('<ButtonRelease-1>',app.on_up)):
        app.cv_edit.bind(event,cmd)
    app.cv_edit.bind('<Configure>',lambda event:app.draw_edit())
    # Table schema stays identical to the existing fill/export functions.
    page=pages[2]
    heading(page,'ตารางรายชิ้น','ตรวจสถานะ ตำแหน่ง และเหตุผลของแต่ละรายการ')
    table=card(page);table.pack(fill='both',expand=True)
    top=tk.Frame(table,bg=WHITE);top.pack(fill='x',padx=12,pady=12)
    label(top,'รายการผลตรวจ',11,True).pack(side='left')
    label(top,'ดับเบิลคลิกแถวเพื่อดูภาพขยายและคะแนน',9,fg=MUTED).pack(side='left',padx=15)
    filt=ttk.Combobox(top,textvariable=app.filt,values=['ทั้งหมด','เฉพาะที่ผิดปกติ'],state='readonly',width=20)
    filt.pack(side='right');filt.bind('<<ComboboxSelected>>',lambda event:app.fill_table())
    holder=tk.Frame(table,bg=WHITE);holder.pack(fill='both',expand=True)
    cols=('id','kind','status','หาย','แนวตั้ง','แนวนอน','pos','note')
    app.tree=ttk.Treeview(holder,columns=cols,show='headings',height=10)
    for col,title,width in zip(cols,('ID','ประเภท','สถานะ','หาย','แนวตั้ง','แนวนอน','ตำแหน่ง (X,Y)','เหตุผล'),(50,70,90,60,65,65,150,480)):
        app.tree.heading(col,text=title);app.tree.column(col,width=width,minwidth=45,stretch=(col=='note'))
    vertical=ttk.Scrollbar(holder,orient='vertical',command=app.tree.yview)
    horizontal=ttk.Scrollbar(table,orient='horizontal',command=app.tree.xview)
    app.tree.configure(yscrollcommand=vertical.set,xscrollcommand=horizontal.set)
    vertical.pack(side='right',fill='y');app.tree.pack(fill='both',expand=True);horizontal.pack(fill='x')
    for tag,bg,fg in (('OK','#f2faf6','#166347'),('MISSING','#fff0f2','#ad223d'),('PARTIAL','#fff7e8','#995c00'),('SKIP','#f4f6fa',MUTED)):
        app.tree.tag_configure(tag,background=bg,foreground=fg)
    # Settings page uses the same Tk variables, validation and persistence.
    page=pages[3]
    heading(page,'ตั้งค่าการตรวจสอบ','จัดการโมเดล เกณฑ์การตรวจ และไฟล์ Config')
    columns=tk.Frame(page,bg=BG);columns.pack(fill='x')
    columns.columnconfigure(0,weight=1,uniform='settings');columns.columnconfigure(1,weight=1,uniform='settings')
    left=card(columns);left.grid(row=0,column=0,sticky='nsew',padx=(0,12))
    right=card(columns);right.grid(row=0,column=1,sticky='nsew')
    label(left,'พารามิเตอร์การตรวจ',12,True).pack(anchor='w',padx=16,pady=(16,12))
    label(left,'โมเดล',9).pack(anchor='w',padx=16)
    app.model_box=ttk.Combobox(left,textvariable=app.model,values=app._known_models())
    app.model_box.pack(fill='x',padx=16,pady=5)
    for event in ('<<ComboboxSelected>>','<FocusOut>','<Return>'):
        app.model_box.bind(event,lambda event:app._on_model_change())
    label(left,'ใช้จัดชื่อกลุ่มผลตรวจ ไม่เปลี่ยน Master อัตโนมัติ',8,fg=MUTED).pack(anchor='w',padx=16,pady=(0,12))
    label(left,'NG เมื่อหาย ≥ %',9).pack(anchor='w',padx=16)
    ttk.Spinbox(left,from_=5,to=80,increment=5,textvariable=app.match_pct,command=app._save_match).pack(fill='x',padx=16,pady=5)
    label(left,'เกณฑ์พื้นที่หายบางส่วน แยกจากเกณฑ์ 80% ของแต่ละช่อง',8,fg=MUTED).pack(anchor='w',padx=16,pady=(0,10))
    button(left,'ตั้งค่าคมชัด',app.open_cfg).pack(anchor='w',padx=16,pady=(0,12))
    ttk.Checkbutton(left,text='ใช้ตัวตรวจคมชัด',variable=app.use_sharp).pack(anchor='w',padx=13,pady=(0,12))
    label(right,'การบันทึกและ Config',12,True).pack(anchor='w',padx=16,pady=(16,12))
    ttk.Checkbutton(right,text='บันทึกผลอัตโนมัติ',variable=app.auto_save,command=app._save_plus).pack(anchor='w',padx=13,pady=4)
    label(right,'ผลเก็บในโฟลเดอร์ results แยกตามโมเดลและวันที่',8,fg=MUTED).pack(anchor='w',padx=16,pady=(4,12))
    configrow=tk.Frame(right,bg=WHITE);configrow.pack(fill='x',padx=16,pady=4)
    button(configrow,'โหลด Config',app.load_cfg).pack(side='left',padx=(0,6))
    button(configrow,'บันทึก Config',app.save_cfg).pack(side='left')
    ttk.Entry(right,textvariable=app.cfg_path).pack(fill='x',padx=16,pady=(6,12))
    ttk.Checkbutton(right,text='Master แบบ CAD: ตัดเฉพาะมาร์ค',variable=app.use_prep,command=app._save_plus).pack(anchor='w',padx=13,pady=4)
    row=tk.Frame(right,bg=WHITE);row.pack(fill='x',padx=16,pady=(4,16))
    label(row,'สีภาพ',9).pack(side='left',padx=(0,8))
    from mark_ui_plus import MODES
    ttk.Combobox(row,textvariable=app.pol_mode,values=list(MODES),state='readonly').pack(side='left',fill='x',expand=True)
    # Preserve legacy settings in a separate dialog; nothing is removed.
    def legacy_settings():
        win=tk.Toplevel(app);win.title('ตั้งค่าการตรวจเดิม');win.configure(bg=WHITE)
        label(win,'ค่าชุดนี้ใช้กับตัวตรวจเดิม บางค่าไม่ควบคุม final',9,fg=MUTED).grid(row=0,column=0,columnspan=2,padx=16,pady=12)
        keys=('min_extent','min_loss','tol_px','stroke_tol','local_search','min_area','merge_gap','dash_edge_ratio','dash_min_count')
        for i,key in enumerate(keys,1):
            label(win,key).grid(row=i,column=0,sticky='w',padx=16,pady=4)
            ttk.Entry(win,textvariable=app.p[key],width=15).grid(row=i,column=1,padx=16,pady=4)
        for i,(key,text) in enumerate((('check_dash','ไม่ตรวจเส้นประ/สเกล'),('check_blur','ข้ามบริเวณภาพเบลอ'),('check_extra','แสดงหมึกเกิน')),len(keys)+1):
            ttk.Checkbutton(win,text=text,variable=app.p[key]).grid(row=i,column=0,columnspan=2,sticky='w',padx=16,pady=4)
        button(win,'คืนค่าเริ่มต้น',app.reset_settings).grid(row=14,column=0,padx=16,pady=12)
        button(win,'ปิด',win.destroy).grid(row=14,column=1,padx=16,pady=12)
    button(page,'ตั้งค่าตัวตรวจเดิมเพิ่มเติม',legacy_settings).pack(anchor='w',pady=12)
    # Existing crop-aware live preview wrapper for the replacement Test card.
    original_set=app.pn_test.set
    def set_test(img):
        if app._crop_keep and app.live and img is not None and img is app.live_frame:
            from mark_ui_sharp import apply_crop
            img=apply_crop(img,app._crop_keep)
        original_set(img)
    app.pn_test.set=set_test
    from quadrant_detail import bind_details
    bind_details(app)
    app._crop_label()
    if app.master_img is not None:app.pn_master.set(app.master_img)
    if app.test_img is not None:app.pn_test.set(app.test_img)
    app.fill_table()
    def selected(event=None):
        active=nb.index(nb.select())
        for i,(nav_button,underline) in enumerate(nav_buttons):
            nav_button.configure(bg=BLUE if active==i else '#eaf0fb',fg=WHITE if active==i else NAVY,activebackground='#174bbb' if active==i else '#d6e4ff',activeforeground=WHITE if active==i else NAVY)
            underline.configure(bg=BLUE if active==i else WHITE)
        if nb.select()==str(pages[1]):app.after_idle(app.draw_edit)
    nb.bind('<<NotebookTabChanged>>',selected)
    def resize(event):
        if event.widget is app:
            margin=16
            nb.pack_configure(padx=margin)
            nav_inner.pack_configure(padx=margin)
    app.bind('<Configure>',resize,add='+')
    selected()
    app.modern_pages=pages
