from pathlib import Path
import argparse, json
from .synthetic import build_demo
from .pipeline import build_gallery

def main():
    ap=argparse.ArgumentParser(description='Holographic Postcards: 2.5D postcards with artifact-aware camera trajectories')
    p=ap.add_subparsers(dest='action',required=True)
    d=p.add_parser('demo',help='Build synthetic integration-test scenes and the interactive gallery')
    b=p.add_parser('build',help='Build gallery from Middlebury scene folders')
    b.add_argument('--scenes',nargs='+',required=True,help='directories with im0.png, im1.png and disp0.pfm')
    for sub in (d,b):
        sub.add_argument('--site',default='site')
        sub.add_argument('--width',type=int,default=700)
        sub.add_argument('--frames',type=int,default=25)
        sub.add_argument('--hole-budget',type=float,default=.04)
        sub.add_argument('--edge-budget',type=float,default=.21)
        sub.add_argument('--fixed-amplitude',type=float,default=1.)
        sub.add_argument('--max-amplitude',type=float,default=1.)
    args=ap.parse_args()
    if args.action=='demo': scenes=build_demo(Path('data')/'demo')
    else: scenes=[Path(x) for x in args.scenes]
    data=build_gallery(scenes,args.site,args.width,args.frames,args.hole_budget,
                       args.edge_budget,args.fixed_amplitude,args.max_amplitude)
    for x in data['scenes']:
        a=x['optimized'];f=x['fixed']
        print(x['name'], 'optimized pose:',round(a['pose'],3),
              '| fixed holes:',round(f['hole_fraction'],4),
              '| optimized holes:',round(a['hole_fraction'],4))
        if x['reference_metrics_at_pose_one']:
            print('  reference pose 1 PSNR:',round(x['reference_metrics_at_pose_one']['psnr'],2),
                  'SSIM:',round(x['reference_metrics_at_pose_one']['ssim'],3))
    print('Serve with: python -m http.server 8000 --directory',args.site)

if __name__=='__main__':main()
