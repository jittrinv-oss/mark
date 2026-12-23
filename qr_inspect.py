"""Detailed QR payload and module inspection; no generative image recovery."""
import cv2
import numpy as np


def references(master):
    gray=cv2.cvtColor(master,cv2.COLOR_BGR2GRAY)
    detector=cv2.QRCodeDetector()
    for image in (gray,255-gray):
        try:
            ok,data,points,grids=detector.detectAndDecodeMulti(image)
            if ok:
                result=[]
                for text,quad,grid in zip(data,points,grids):
                    if text and grid is not None:
                        result.append(dict(data=text,quad=quad.astype(np.float32),grid=(grid<128)))
                if result:
                    return result
        except cv2.error:
            pass
        text,points,grid=detector.detectAndDecode(image)
        if text and points is not None and grid is not None:
            return [dict(data=text,quad=points.reshape(4,2).astype(np.float32),grid=(grid<128))]
    return []


def inspect(reference,photo,cfg=None):
    cfg=cfg or {}
    expected=reference["grid"]
    n=expected.shape[0]
    quad=reference["quad"]
    edges=np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1)
    pitch=float(np.clip(np.median(edges)/n,8.,20.))
    pad=4
    size=int(np.ceil((n+2*pad)*pitch))
    source_quad=quad.copy()
    source_data=""
    margin=max(12,int(0.18*float(np.max(edges))))
    x0,y0=np.maximum(0,np.floor(quad.min(axis=0)-margin)).astype(int)
    x1,y1=np.minimum([photo.shape[1],photo.shape[0]],np.ceil(quad.max(axis=0)+margin)).astype(int)
    roi=photo[y0:y1,x0:x1]
    if roi.size:
        gray_roi=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        for candidate in (gray_roi,255-gray_roi):
            text,points,_=cv2.QRCodeDetector().detectAndDecode(candidate)
            if text and points is not None:
                actual=points.reshape(4,2).astype(np.float32)+np.float32([x0,y0])
                area=abs(cv2.contourArea(actual))
                reference_area=abs(cv2.contourArea(quad))
                if 0.5*reference_area<area<2.*reference_area and np.linalg.norm(actual.mean(axis=0)-quad.mean(axis=0))<0.35*np.max(edges):
                    source_quad=actual
                    source_data=text
                    break
    destination=np.float32([[pad*pitch,pad*pitch],[(pad+n)*pitch,pad*pitch],
                           [(pad+n)*pitch,(pad+n)*pitch],[pad*pitch,(pad+n)*pitch]])
    warp=cv2.getPerspectiveTransform(source_quad,destination)
    patch=cv2.warpPerspective(photo,warp,(size,size),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    # Refine the local QR quadrilateral when it is detectable. Global text
    # registration alone can be a fraction of a module off at the QR edges.
    decoded=source_data
    decode_method="source_roi" if decoded else None
    detector=cv2.QRCodeDetector()
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    for image in (gray,255-gray):
        text,points,_=detector.detectAndDecode(image)
        if points is not None and text:
            local=points.reshape(4,2).astype(np.float32)
            if abs(cv2.contourArea(local))>0.25*(n*pitch)**2:
                refinement=cv2.getPerspectiveTransform(local,destination)
                patch=cv2.warpPerspective(patch,refinement,(size,size),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
                warp=refinement@warp
                decoded=text
                decode_method="rectified_image"
                break
    finder=np.zeros_like(expected,dtype=bool)
    finder[:8,:8]=True;finder[:8,-8:]=True;finder[-8:,:8]=True
    if n>=25:
        finder[n-9:n-4,n-9:n-4]=True
    yy,xx=np.indices((n,n),dtype=np.float32)
    xx=(xx+pad+0.5)*pitch;yy=(yy+pad+0.5)*pitch
    centre=(pad+n/2)*pitch
    channels=[cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)]+list(cv2.split(patch))
    best=None
    for channel in channels:
        smooth=cv2.GaussianBlur(channel.astype(np.float32),(3,3),0.6)
        signal=smooth-cv2.GaussianBlur(smooth,(0,0),6.0*pitch)
        for scale in (0.97,1.0,1.03):
            for dy in np.array((-.375,-.1875,0.,.1875,.375))*pitch:
                for dx in np.array((-.375,-.1875,0.,.1875,.375))*pitch:
                    mx=(xx-centre)*scale+centre+dx
                    my=(yy-centre)*scale+centre+dy
                    samples=[]
                    for sy,sx in ((0.,0.),(-1.,-1.),(-1.,1.),(1.,-1.),(1.,1.)):
                        samples.append(cv2.remap(signal,(mx+sx*pitch/8).astype(np.float32),(my+sy*pitch/8).astype(np.float32),cv2.INTER_LINEAR))
                    values=np.median(samples,axis=0)
                    black=values[finder&expected];white=values[finder&~expected]
                    b=float(np.median(black));w=float(np.median(white))
                    contrast=abs(b-w)
                    if contrast<1:
                        continue
                    strength=(values-w)/(b-w)
                    predicted=strength>0.5
                    agreement=float((predicted[finder]==expected[finder]).mean())
                    separation=min(1.,contrast/(float(np.std(values[finder]))+1e-6))
                    target=expected[finder].astype(np.float32)
                    target-=target.mean()
                    actual=strength[finder]-float(strength[finder].mean())
                    correlation=float((target*actual).sum()/(np.sqrt((target*target).sum()*(actual*actual).sum())+1e-6))
                    quality=agreement+0.1*correlation
                    if best is None or quality>best[0]:
                        best=(quality,strength,predicted,agreement,contrast,mx,my,values)
    if best is None:
        return dict(status="SKIP",unclear=True,reason="QR contrast is insufficient",bad_modules=[],data_match=None)
    _,strength,predicted,agreement,contrast,mx,my,values=best
    difference=predicted!=expected
    uncertain=np.abs(strength-0.5)<0.12
    # A module may remain decodable through QR error correction; keep visual
    # damage separate from payload validity.
    det=cv2.QRCodeDetector()
    gray=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY)
    for image in (gray,255-gray):
        text,_,_=det.detectAndDecode(image)
        if text:
            decoded=text;decode_method="rectified_image";break
    # Decode only the measured module classes. No Master bits or expected
    # payload are copied into this image; error correction remains the decoder's.
    if not decoded and agreement>=0.95 and contrast>=3 and float(uncertain.mean())<=0.05:
        observed=np.where(predicted,0,255).astype(np.uint8)
        observed=np.pad(observed,4,mode="constant",constant_values=255)
        observed=cv2.resize(observed,None,fx=10,fy=10,interpolation=cv2.INTER_NEAREST)
        text,_,_=det.detectAndDecode(observed)
        if text:
            decoded=text
            decode_method="observed_module_grid"
    bad=[]
    inverse=np.linalg.inv(warp)
    for row,col in np.argwhere(difference):
        cx,cy=float(mx[row,col]),float(my[row,col])
        cell=np.float32([[cx-pitch*.45,cy-pitch*.45],[cx+pitch*.45,cy-pitch*.45],
                         [cx+pitch*.45,cy+pitch*.45],[cx-pitch*.45,cy+pitch*.45]])
        projected=cv2.perspectiveTransform(cell.reshape(-1,1,2),inverse).reshape(-1,2)
        bad.append(dict(row=int(row),col=int(col),expected_ink=bool(expected[row,col]),
                        uncertain=bool(uncertain[row,col]),polygon=projected.tolist()))
    maximum=int(cfg.get("qr_max_bad_modules",0))
    mismatch=len(bad)
    readable=bool(decoded)
    data_match=(decoded==reference["data"]) if readable else None
    unclear=agreement<0.85 or contrast<3 or float(uncertain.mean())>0.12
    if readable and not data_match:
        status,reason="MISSING","QR payload differs from Master"
        unclear=False
    elif mismatch>maximum and not unclear:
        status,reason="PARTIAL",f"QR pattern differs in {mismatch}/{n*n} modules"
        unclear=False
    elif unclear or not readable:
        status,reason="SKIP","QR cannot be verified completely; retake"
        unclear=True
    else:
        status,reason="OK","QR payload and modules match Master"
    return dict(status=status,unclear=unclear,reason=reason,bad_modules=bad,grid_size=n,
                checked_modules=n*n,mismatch_modules=mismatch,uncertain_modules=int(uncertain.sum()),
                finder_agreement=float(agreement),contrast=float(contrast),readable=readable,
                data_match=data_match,decode_method=decode_method,master_data=reference["data"],test_data=decoded,
                quad=quad.tolist())
