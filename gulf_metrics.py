"""Archived Gulf metric functions. See provenance.json."""
import math

def overlap(boxes,truth):
 import numpy as np
 a=np.array(boxes,float).reshape(-1,4);b=np.array(truth,float).reshape(-1,4)
 wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]));inter=wh.prod(2)
 area=np.maximum(0,a[:,2:]-a[:,:2]).prod(1);ba=np.maximum(0,b[:,2:]-b[:,:2]).prod(1)
 return inter/np.maximum(area[:,None]+ba[None,:]-inter,1e-300),inter,area

def union_area(boxes):
 xs=sorted({v for b in boxes for v in [b[0],b[2]]});total=0.
 for l,r in zip(xs,xs[1:]):
  end=-math.inf;h=0.
  for a,b in sorted((p[1],p[3]) for p in boxes if p[0]<r and p[2]>l):h+=max(0.,b-max(a,end));end=max(end,b)
  total+=(r-l)*h
 return total

def evaluate(rows,preds,targets,selected):
 import numpy as np
 total={'strict':0,'weak':0,'boxes':0,'unknown':0,'annotation_negative_alarms':0,'annotation_negative_boxes':0,'annotation_negative_union_sum':0.,'opened_images':0}
 strict=set();parents=set();alarms=set();per=[]
 for r in rows:
  i=r['image_index'];truth=targets[i];boxes=[preds[i]['boxes'][j] for j in selected[i]]
  iou,inter,area=overlap(boxes,[t['box'] for t in truth]);weak=(iou>=.1)|(inter/np.maximum(area[:,None],1)>=.5);hits=(iou>=.5).any(0)
  total['strict']+=int(hits.sum());total['weak']+=int(weak.any(0).sum());total['boxes']+=len(boxes);total['opened_images']+=bool(boxes)
  for j in np.flatnonzero(hits):strict.add((i,truth[j]['global_component_id']));parents.add(truth[j]['parent_event_id'])
  if truth:total['unknown']+=int((~weak.any(1)).sum())
  elif boxes:
   total['annotation_negative_alarms']+=1;total['annotation_negative_boxes']+=len(boxes);total['annotation_negative_union_sum']+=union_area(boxes)/(640*640);alarms.add(i)
  per.append({'image_index':i,'group':r['group'],'mask_positive':bool(truth),'strict':int(hits.sum()),'weak':int(weak.any(0).sum()),'boxes':len(boxes),'selected_rows':selected[i]})
 total['parent_event_support']=len(parents)
 return total,strict,parents,alarms,per
