"""SATEF virtual bounding-box research demo.

Observations come from YOLO (preferred) or an OpenCV HOG fallback.
Virtual boxes extrapolate *last observed* motion during temporary missed detections.
Displayed percentages are heuristic evidence-retention scores, NOT calibrated probabilities
and must not be described as measured prediction accuracy.

Usage:
 python satef_virtual_boxes.py --source clip.mp4 --detector hog --output virtual_demo.mp4
 python satef_virtual_boxes.py --source clip.mp4 --detector yolo --output virtual_demo.mp4
 python satef_virtual_boxes.py --source 0 --detector yolo --display
"""
import argparse, csv, math, time
from pathlib import Path
import cv2
import numpy as np

class PersonDetector:
    def __init__(self, model_type='hog', threshold=.25):
        self.model_type=model_type
        self.threshold=threshold
        if model_type=='yolo':
            from ultralytics import YOLO
            self.yolo=YOLO('yolo11n.pt')
        elif model_type=='hog':
            self.hog=cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        else: raise ValueError('Detector must be yolo or hog')
    def predict(self,frame):
        if self.model_type=='yolo':
            result=self.yolo.predict(frame,classes=[0],conf=self.threshold,verbose=False,imgsz=640)[0]
            return [(b.xyxy[0].cpu().numpy().astype(float),float(b.conf[0])) for b in result.boxes]
        rects,weights=self.hog.detectMultiScale(frame,winStride=(4,4),padding=(8,8),scale=1.05)
        out=[]
        for (x,y,w,h),weight in zip(rects,weights):
            if float(weight)<.35:continue
            conf=1/(1+math.exp(-float(weight)))
            out.append((np.array([x,y,x+w,y+h],float),conf))
        return out

def glare_mask(frame):
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    mask=((hsv[:,:,2]>240)&(hsv[:,:,1]<100)).astype(np.uint8)*255
    return cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))

def glare_frac(box,mask):
    h,w=mask.shape
    x1,y1,x2,y2=np.round(box).astype(int)
    x1=int(np.clip(x1,0,w));x2=int(np.clip(x2,0,w));y1=int(np.clip(y1,0,h));y2=int(np.clip(y2,0,h))
    if x2<=x1 or y2<=y1:return 0.
    return float(np.mean(mask[y1:y2,x1:x2]>0))

def midpoint(b):return (b[:2]+b[2:])/2

def reliability(base,age,velocity,glare,decay):
    # Explicitly a hand-designed, uncalibrated score; never label as 'accuracy'.
    speed=min(1.,float(np.linalg.norm(velocity))/75.)
    return float(np.clip(base*math.exp(-decay*age*(1+0.6*speed))*(1-.20*glare),0,1))

def annotate(img,tracks,mask,tstamp,mode):
    out=img.copy();h,w=img.shape[:2]
    # Small outline for visible saturated areas; do not hide the actual evidence.
    overlay=np.zeros_like(img);overlay[:,:,2]=mask
    out=cv2.addWeighted(out,1,overlay,.10,0)
    cv2.rectangle(out,(0,0),(w,52),(16,24,44),-1)
    header='SATEF: VIRTUAL PEDESTRIAN BOXES' if mode=='satef' else 'BASELINE: CURRENT DETECTIONS ONLY'
    cv2.putText(out,header,(12,21),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),2,cv2.LINE_AA)
    cv2.putText(out,f'Time {tstamp:.2f}s  |  Green: YOLO/HOG observation   Amber: predicted', (12,42),cv2.FONT_HERSHEY_SIMPLEX,.35,(240,234,227),1,cv2.LINE_AA)
    for tr in tracks:
        x1,y1,x2,y2=np.round(tr['box']).astype(int)
        x1=int(np.clip(x1,0,w-1));x2=int(np.clip(x2,0,w-1))
        y1=int(np.clip(y1,0,h-1));y2=int(np.clip(y2,0,h-1))
        if x2<=x1 or y2<=y1:continue
        if tr['observed']:
            color=(80,210,100);label=f"ID {tr['id']} OBSERVED {100*tr['score']:.0f}%"
        else:
            color=(0,188,255);label=f"ID {tr['id']} VIRTUAL {100*tr['score']:.0f}%"
        thickness=2
        if not tr['observed']:
            # Interrupted rectangle edges visibly distinguish predicted from measured detections.
            seg=10
            for x in range(x1,x2,seg*2):
                cv2.line(out,(x,y1),(min(x+seg,x2),y1),color,thickness)
                cv2.line(out,(x,y2),(min(x+seg,x2),y2),color,thickness)
            for y in range(y1,y2,seg*2):
                cv2.line(out,(x1,y),(x1,min(y+seg,y2)),color,thickness)
                cv2.line(out,(x2,y),(x2,min(y+seg,y2)),color,thickness)
        else:cv2.rectangle(out,(x1,y1),(x2,y2),color,thickness)
        fontsize=.42
        labelw=min(w-x1-1,max(130,int(len(label)*8.2)))
        ty=max(52,y1-23)
        cv2.rectangle(out,(x1,ty),(x1+labelw,ty+20),color,-1)
        cv2.putText(out,label,(x1+3,ty+14),cv2.FONT_HERSHEY_SIMPLEX,fontsize,(11,18,35),1,cv2.LINE_AA)
    return out

def process(source,output,detector='hog',min_conf=.26,virtual_seconds=4.2,decay=.34,display=False,detect_every=3):
    src=int(source) if str(source).isdigit() else str(source)
    cap=cv2.VideoCapture(src)
    if not cap.isOpened():raise RuntimeError(f'Cannot open {source}')
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));fps=float(cap.get(cv2.CAP_PROP_FPS))
    if not 1<=fps<=120:fps=20.
    writer=None;Path(output).parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w*2,h))
    if not writer.isOpened():raise RuntimeError('Cannot create output MP4')
    model=PersonDetector(detector,min_conf)
    tracks=[];next_id=1;logs=[];frame_index=0
    print(f'Processing {source} ({w}x{h} at {fps}fps), using {detector}',flush=True)
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            now=frame_index/fps if not isinstance(src,int) else time.monotonic()
            mask=glare_mask(frame)
            observations=model.predict(frame) if frame_index%detect_every==0 else []
            for t in tracks:t['observed']=False
            assigned=set()
            # Match using the predicted current location, not a stale last-seen location.
            for box,conf in sorted(observations,key=lambda z:-z[1]):
                best=None;best_dist=float('inf')
                for tr in tracks:
                    if tr['id'] in assigned:continue
                    dt=max(0,now-tr['time'])
                    candidate=tr['box']+np.tile(tr['velocity'],2)*dt
                    dist=float(np.linalg.norm(midpoint(box)-midpoint(candidate)))
                    gate=max(45,float(np.linalg.norm(box[2:]-box[:2]))*.75)
                    if dist<gate and dist<best_dist:best=tr;best_dist=dist
                if best is None:
                    best={'id':next_id,'box':box.copy(),'velocity':np.zeros(2),
                          'time':now,'last_observed':now,'original_conf':conf,
                          'score':conf,'observed':True}
                    tracks.append(best);next_id+=1
                else:
                    dt=max(.04,now-best['last_observed'])
                    new_velocity=np.clip((midpoint(box)-midpoint(best['box']))/dt,-65,65)
                    best['velocity']=.75*best['velocity']+.25*new_velocity
                    best.update(box=box.copy(),time=now,last_observed=now,
                                original_conf=conf,score=conf,observed=True)
                assigned.add(best['id'])
            view_tracks=[]
            for tr in tracks:
                if not tr['observed']:
                    age=max(0,now-tr['last_observed'])
                    if age>virtual_seconds:continue
                    elapsed=max(0,now-tr['time'])
                    tr['box']=tr['box']+np.tile(tr['velocity'],2)*elapsed
                    tr['time']=now
                    glare=glare_frac(tr['box'],mask)
                    tr['score']=reliability(tr['original_conf'],age,tr['velocity'],glare,decay)
                else:age=0;glare=glare_frac(tr['box'],mask)
                view_tracks.append(tr)
                logs.append({'frame':frame_index,'time_s':round(frame_index/fps,3),'id':tr['id'],
                             'state':'observed' if tr['observed'] else 'virtual',
                             'reliability_pct':round(100*tr['score'],2),'age_s':round(age,3),
                             'glare_in_box_pct':round(100*glare,2),
                             'box_x1':round(float(tr['box'][0]),1),'box_y1':round(float(tr['box'][1]),1),
                             'box_x2':round(float(tr['box'][2]),1),'box_y2':round(float(tr['box'][3]),1)})
            tracks=[t for t in tracks if now-t['last_observed']<=virtual_seconds]
            baseline=annotate(frame,[t for t in view_tracks if t['observed']],mask,frame_index/fps,'baseline')
            proposal=annotate(frame,view_tracks,mask,frame_index/fps,'satef')
            cv2.putText(proposal,'DEMO reliability score: heuristic, not calibrated',(12,h-11),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1,cv2.LINE_AA)
            joined=np.hstack((baseline,proposal));writer.write(joined)
            if display:
                cv2.imshow('SATEF virtual boxes',joined)
                if cv2.waitKey(1)&255==27:break
            frame_index+=1
            if frame_index%48==0:print('Frames:',frame_index,flush=True)
    finally:
        cap.release();writer.release()
        if display:cv2.destroyAllWindows()
    csv_path=str(Path(output).with_suffix('.csv'))
    with open(csv_path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['frame','time_s','id','state','reliability_pct','age_s','glare_in_box_pct','box_x1','box_y1','box_x2','box_y2']);writer.writeheader();writer.writerows(logs)
    print(f'Done: {output} | {csv_path} | {frame_index} frames',flush=True)
    return output,csv_path

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True,help='MP4 path, RTSP URL or 0 for webcam')
    p.add_argument('--output',default='virtual_boxes.mp4')
    p.add_argument('--detector',default='hog',choices=['yolo','hog'])
    p.add_argument('--confidence',type=float,default=.26)
    p.add_argument('--virtual-seconds',type=float,default=4.2)
    p.add_argument('--decay',type=float,default=.34)
    p.add_argument('--display',action='store_true')
    p.add_argument('--detect-every',type=int,default=3,help='Run detector every N frames; useful for slow CPUs')
    a=p.parse_args()
    process(a.source,a.output,a.detector,a.confidence,a.virtual_seconds,a.decay,a.display,a.detect_every)
