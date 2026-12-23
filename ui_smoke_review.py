import sys
sys.path.insert(0, 'D:\\MarkInspect v8 Windows installer\\MarkInspect_v8_Install_Windows\\app')
import tkinter as tk
from pathlib import Path
import cv2,numpy as np,json
from mark_ui_sharp import SharpApp
import sharp_check as SC
app=SharpApp()
app.geometry('1440x900+0+0')
app.auto_save.set(False)
app.filt.set("\u0e17\u0e31\u0e49\u0e07\u0e2b\u0e21\u0e14")
paths=list(Path('C:/MarkInspect/results').rglob('103429_NG/report.json'))
if paths:
 p=paths[0];saved=json.loads(p.read_text(encoding='utf-8'))
 read=lambda p:cv2.imdecode(np.fromfile(str(p),np.uint8),1)
 master=read(saved['master_file']);test=read(p.parent/'2_test.png')
 app.master_img=app.master_full=master
 app.master_path.set(saved['master_file'])
 app.test_img=test;app.test_path.set(str(p.parent/'2_test.png'))
 app.pn_master.set(master);app.pn_test.set(test)
 result=SC.inspect(master,test,SC.load_config(),[],None,True)
 app._sharp_done(result)
app.update()
for page in app.modern_pages:
 app.modern_notebook.select(page);app.update()
 assert page.winfo_ismapped()
app.modern_notebook.select(app.modern_pages[0]);app.update()
assert app.pn_result.cv.winfo_height()>180,app.pn_result.cv.winfo_height()
assert app.tree.get_children()
print('UI smoke passed: four pages, real inspection result, populated table',flush=True)
import subprocess
folder=Path(r'D:\MarkInspect v8 Windows installer\verification_ui_2_0')
folder.mkdir(exist_ok=True)
app.attributes('-topmost',True)
for i,page in enumerate(app.modern_pages):
 app.modern_notebook.select(page);app.update();app.lift();app.update()
 path=str(folder/('page_'+str(i+1)+'.png'))
 script="Add-Type -AssemblyName System.Drawing; $b=New-Object Drawing.Bitmap 1440,900; $g=[Drawing.Graphics]::FromImage($b); $g.CopyFromScreen(0,0,0,0,[Drawing.Size]::new(1440,900)); $b.Save('"+path+"',[Drawing.Imaging.ImageFormat]::Png); $g.Dispose(); $b.Dispose()"
 subprocess.run(['powershell','-NoProfile','-Command',script],check=True,creationflags=0x08000000)
app.destroy()
print('Saved four UI review screenshots',flush=True)
