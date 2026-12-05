"""User-directed subject selection from a paused-frame bounding rectangle.

The box is an identity constraint, not an instruction to select the largest
moving object.  Motion is used to refine the selected object across the shot;
if a mask is temporarily missing, retain the predicted location rather than
switch to another person.  A manually chosen box can anchor a stationary pose.
"""
import cv2
import numpy as np

from .motion import subject_mask


def project_box(box, transform):
    """Warp XYXY pixel rectangle through a 3x3 camera transform."""
    x0, y0, x1, y1 = box
    corners = np.array([[x0,y0,1],[x1,y0,1],[x0,y1,1],[x1,y1,1]],float).T
    xy = (transform @ corners)[:2]
    return np.array([xy[0].min(),xy[1].min(),xy[0].max(),xy[1].max()])


def box_at(center, size):
    w,h = size
    return np.array([center[0]-w/2,center[1]-h/2,
                     center[0]+w/2,center[1]+h/2],float)



def match_target_box(previous, current, old_box, predicted_box):
    """Follow the appearance of a manually boxed subject between samples.

    This works while the person is stationary relative to the background, where
    background subtraction cannot provide a component.  The search is local:
    it never scans the entire scene for a different person.
    """
    h,w=current.shape[:2]
    ox0,oy0,ox1,oy1=np.round(old_box).astype(int)
    ox0,oy0=max(0,ox0),max(0,oy0)
    ox1,oy1=min(w,ox1),min(h,oy1)
    bw,bh=ox1-ox0,oy1-oy0
    if bw<8 or bh<8:
        return None
    template=previous[oy0:oy1,ox0:ox1]
    x0,y0,x1,y1=np.round(predicted_box).astype(int)
    dx=max(12,int(bw*0.9))
    dy=max(10,int(bh*0.45))
    sx0,sy0=max(0,x0-dx),max(0,y0-dy)
    sx1,sy1=min(w,x0+bw+dx),min(h,y0+bh+dy)
    search=current[sy0:sy1,sx0:sx1]
    if search.shape[0]<bh or search.shape[1]<bw:
        return None
    costs=cv2.matchTemplate(search,template,cv2.TM_SQDIFF_NORMED)
    minimum,_,location,_=cv2.minMaxLoc(costs)
    if not np.isfinite(minimum) or minimum>0.38:
        return None
    xx,yy=sx0+location[0],sy0+location[1]
    return np.array([xx,yy,xx+bw,yy+bh],float)


class TargetPath:
    def __init__(self, path, times, threshold, x, y, time, *box):
        self.path = path
        self.times = np.asarray(times, dtype=float)
        self.positions = {}
        self.boxes = {}
        height, width = path.frames[0].shape[:2]
        anchor = int(np.abs(self.times-time).argmin())
        self.anchor_index = anchor
        self.user_box = bool(box)
        if box:
            if len(box) != 4:
                raise ValueError('Target box requires x0, y0, x1, y1.')
            x0,y0,x1,y1 = box
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError('Select a valid rectangle around one person.')
            # Normalize the user-chosen region exactly to the working frame.
            initial_box = np.array([x0*width,y0*height,x1*width,y1*height],float)
            if (initial_box[2]-initial_box[0] < 5 or initial_box[3]-initial_box[1] < 5):
                raise ValueError('The selected person box is too small.')
            initial_center = np.array([(initial_box[0]+initial_box[2])/2,
                                       (initial_box[1]+initial_box[3])/2])
        else:
            initial_center = np.array([x*width,y*height],float)
            initial_box = None
        background, coverage = path.background(anchor)
        mask, center = subject_mask(
            path.frames[anchor], background, coverage, threshold,
            select_center=initial_center, select_box=initial_box, strict=True,
        )
        if center is None and initial_box is None:
            raise ValueError('Could not detect the chosen moving person. Select a clearer frame.')
        if center is None:
            # The user can correctly box a person who is temporarily still:
            # retain the explicit identity rather than silently picking another.
            center = initial_center
        self.positions[anchor] = np.asarray(initial_center if self.user_box else center,float)
        if initial_box is not None:
            self.boxes[anchor] = initial_box
        else:
            bx,by,bw,bh=cv2.boundingRect(mask)
            self.boxes[anchor]=np.array([bx,by,bx+bw,by+bh],float)
        self.detected_at_anchor = bool(mask.any())
        base_size=np.maximum(8.0,self.boxes[anchor][2:]-self.boxes[anchor][:2])
        for direction in (-1, +1):
            last_index = anchor
            last_center = self.positions[anchor]
            last_box = self.boxes[anchor]
            missing = 0
            sequence=range(anchor+direction,-1 if direction<0 else len(path.frames),direction)
            for i in sequence:
                if path.shots[i] != path.shots[anchor]:
                    break
                transform=path.poses[i] @ np.linalg.inv(path.poses[last_index])
                estimated=(transform @ [*last_center,1])[:2]
                projected=project_box(last_box,transform)
                match = None
                if self.user_box:
                    match = match_target_box(path.frames[last_index],path.frames[i],last_box,projected)
                    if match is not None:
                        projected=match
                        estimated=(match[:2]+match[2:])/2
                # Allow motion since the last sample, but not another person's
                # much larger region on the far side of the shot.
                padding=np.maximum(10,base_size*.35)
                search=projected+[-padding[0],-padding[1],padding[0],padding[1]]
                bg, valid=path.background(i)
                mask, center=subject_mask(
                    path.frames[i],bg,valid,threshold,
                    select_center=estimated,select_box=search,strict=True,
                )
                if center is None:
                    missing+=1
                    if match is not None:
                        # The appearance can be tracked even when the person
                        # stops and merges into the median background.
                        self.positions[i]=estimated.copy()
                        self.boxes[i]=projected.copy()
                        missing=0
                    if missing>=8:
                        break
                    last_box=projected
                    last_center=estimated
                    last_index=i
                    continue
                found=np.asarray(center,float)
                if match is not None:
                    # The motion component may be only an arm. A full-person
                    # template is more stable for an explicit user box.
                    found=0.75*estimated+0.25*found
                # Reject sudden jumps that cannot be explained by target motion.
                if np.linalg.norm(found-estimated)>max(18,0.7*max(base_size)):
                    missing+=1
                    if missing>=8:
                        break
                    last_center=estimated
                    last_box=projected
                    last_index=i
                    continue
                self.positions[i]=found
                # Keep the explicitly selected person's dimensions; using a
                # merged component's bounding box would absorb a bystander.
                if self.user_box:
                    self.boxes[i]=box_at(found,base_size)
                else:
                    bx,by,bw,bh=cv2.boundingRect(mask)
                    self.boxes[i]=np.array([bx,by,bx+bw,by+bh],float)
                last_center,last_box,last_index=found,self.boxes[i],i
                missing=0

    def _nearest(self,index):
        if index in self.positions:
            return index
        valid=[i for i in self.positions if self.path.shots[i]==self.path.shots[index]]
        if not valid:
            return None
        closest=min(valid,key=lambda i:abs(i-index))
        if abs(self.times[index]-self.times[closest])>0.45:
            return None
        return closest

    def center_for_anchor(self,index):
        closest=self._nearest(index)
        if closest is None:
            return None
        transform=self.path.poses[index] @ np.linalg.inv(self.path.poses[closest])
        return (transform @ [*self.positions[closest],1])[:2]

    def box_for_anchor(self,index):
        closest=self._nearest(index)
        if closest is None:
            return None
        transform=self.path.poses[index] @ np.linalg.inv(self.path.poses[closest])
        return project_box(self.boxes[closest],transform)

    def anchor_mask(self):
        """Return the actual foreground estimate at the user's chosen frame."""
        i=self.anchor_index
        bg,valid=self.path.background(i)
        return subject_mask(self.path.frames[i],bg,valid,25,
                            select_center=self.center_for_anchor(i),
                            select_box=self.box_for_anchor(i),strict=True)[0]
