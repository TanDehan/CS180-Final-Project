"""Reproducible evaluation over three composition styles and moment counts.
Prints and writes a CSV. The test clip is procedurally generated, not DAVIS.
"""
from pathlib import Path
import csv,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from timeweave.core import load_frames,analyze_frames,select_moments,render_composite

def main():
    frames,times,info=load_frames(ROOT/'assets'/'demo_runner.mp4')
    bg,candidates,warnings=analyze_frames(frames,times)
    rows=[]
    for style in ['clean','balanced','dynamic']:
        for n in [3,5,7]:
            for method in ['uniform','optimized']:
                selected=select_moments(candidates,n,style,method)
                _,_,metrics=render_composite(frames,bg,selected)
                rows.append({'sample':'GENERATED DEMO','style':style,'moments':n,'method':method,**metrics})
    out=ROOT/'outputs'/'demo_benchmark.csv'
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    for row in rows:
        if row['moments']==5:
            print(row['style'],row['method'],row['mean_subject_overlap'],row['mean_pose_center_distance'])
    print('Saved',out)

if __name__=='__main__':main()
