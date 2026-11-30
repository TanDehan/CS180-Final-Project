#!/usr/bin/env python3
"""Generate *actual synthetic-test* analysis figures, a 4-page workshop paper and 5-min slides."""
from pathlib import Path
import json, textwrap
import numpy as np
from PIL import Image as PILImage, ImageOps, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.platypus import (SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import letter
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor

ROOT=Path(__file__).resolve().parent.parent; OUT=ROOT/'outputs';OUT.mkdir(exist_ok=True)
scenes=json.loads((ROOT/'site/gallery.json').read_text())['scenes']

def chart():
    fig,axs=plt.subplots(1,2,figsize=(11.3,3.7),constrained_layout=True)
    scene=scenes[0]; pts=scene['candidates']
    x=np.array([p['pose'] for p in pts]);hole=np.array([p['hole_fraction']*100 for p in pts]);edge=np.array([p['edge_hole_fraction']*100 for p in pts]);parallax=np.array([p['parallax_px'] for p in pts])
    axs[0].plot(x,hole,label='Uncovered pixels (%)',lw=2.5)
    axs[0].plot(x,edge,label='Depth-edge holes (%)',lw=2.5)
    axs[0].axhline(4.,ls='--',color='#8e91a8',label='Hole budget: 4%')
    axs[0].axvline(scene['optimized']['pose'],ls=':',color='#bd4970',lw=2,label='Selected pose')
    axs[0].set(xlabel='Camera excursion (relative pose)',ylabel='Estimated risk (%)',title='Predicted disocclusion risk');axs[0].legend(fontsize=8);axs[0].grid(alpha=.17)
    axs[1].plot(x,parallax,lw=2.5,label='Parallax spread')
    axs[1].axvline(scene['optimized']['pose'],ls=':',color='#bd4970',lw=2,label='Selected pose')
    axs[1].set(xlabel='Camera excursion (relative pose)',ylabel='Depth-differential parallax (pixels)',title='More movement = more apparent depth');axs[1].legend(fontsize=8);axs[1].grid(alpha=.17)
    fig.savefig(OUT/'pose_tradeoff.png',dpi=175,bbox_inches='tight');plt.close(fig)

def collage():
    W=1050;panel_w=350;panel_h=245
    canvas=PILImage.new('RGB',(W,panel_h*3+50),(14,23,38));draw=ImageDraw.Draw(canvas)
    for i,s in enumerate(scenes):
        for j,typ in enumerate(['original.jpg','fixed_peak.jpg','optimized_peak.jpg']):
            path=ROOT/'site'/'assets'/s['id']/typ
            im=PILImage.open(path).convert('RGB')
            im=ImageOps.fit(im,(panel_w-12,panel_h-32),method=PILImage.Resampling.LANCZOS)
            x=j*panel_w+6;y=i*panel_h+30
            canvas.paste(im,(x,y))
            draw.text((x+6,y+6),['Original','Fixed pose 1.0','Optimized pose'][j],fill=(240,244,250))
        draw.text((10,i*panel_h+6),s['name'],fill=(128,230,214))
    canvas.save(OUT/'gallery_overview.png')
    canvas.crop((0,0,1050,245)).save(OUT/'single_scene_triptych.png')

def caption_style():
    st=getSampleStyleSheet()
    st.add(ParagraphStyle(name='PaperTitle',parent=st['Title'],fontName='Helvetica-Bold',fontSize=17,leading=20,spaceAfter=5,textColor=colors.HexColor('#182b3f')))
    st.add(ParagraphStyle(name='PaperHead',parent=st['Heading2'],fontName='Helvetica-Bold',fontSize=11.4,leading=14,spaceBefore=9,spaceAfter=4,textColor=colors.HexColor('#1e566d')))
    st.add(ParagraphStyle(name='PaperBody',parent=st['BodyText'],fontSize=9.1,leading=13.1,spaceAfter=7,textColor=colors.HexColor('#253448')))
    st.add(ParagraphStyle(name='PaperSmall',parent=st['BodyText'],fontSize=8,leading=10.8,spaceAfter=6,textColor=colors.HexColor('#40546b')))
    st.add(ParagraphStyle(name='PaperCaption',parent=st['BodyText'],fontSize=8,leading=11,alignment=TA_CENTER,spaceBefore=2,spaceAfter=9,textColor=colors.HexColor('#536375')))
    return st

def report():
    styles=caption_style(); P=lambda s:Paragraph(s,styles['PaperBody']);H=lambda s:Paragraph(s,styles['PaperHead']);S=lambda s:Paragraph(s,styles['PaperSmall'])
    doc=SimpleDocTemplate(str(OUT/'Holographic_Postcards_Workshop_Paper.pdf'),pagesize=letter,rightMargin=45,leftMargin=45,topMargin=49,bottomMargin=49,
        title='Holographic Postcards: Artifact-Aware Camera Trajectories from Single Photographs',author='CS180/280A project prototype')
    story=[]
    story.extend([Paragraph('Holographic Postcards: Artifact-Aware Camera Trajectories for 2.5D Photography',styles['PaperTitle']),
     S('CS180/280A Final Project · Research-prototype report · Synthetic evaluation completed; Middlebury evaluation pending'),
     H('Abstract'),
     P('We implement an interactive photo animation pipeline that synthesizes nearby views from a single color image and a depth/disparity estimate. The main contribution is a constrained horizontal camera-motion planner that selects the largest parallax excursion meeting explicit missing-pixel and depth-edge artifact budgets. Our prototype uses visibility-aware forward splatting, lightweight inpainting, an offline candidate search, and a browser gallery comparing fixed and optimized camera paths. Three procedural stereo scenes validate the implementation. On these synthetic scenes, predicted uncovered-pixel rates at the fixed full excursion are 10.7–12.4%, while selected constrained excursions have rates of 3.5–3.8%. This is an artifact-versus-motion tradeoff, not a same-pose reconstruction improvement. The official Middlebury 2014 dataset is the selected real-world benchmark but was inaccessible for download in the project-creation workspace; we provide scripts rather than invent empirical results.'),
     H('1. Motivation and research question'),
     P('Parallax transforms flat photographs into an engaging 2.5D illusion: nearer content shifts faster than distant content. However, when the camera moves, single-view renderers expose regions hidden in the source and distort objects at depth discontinuities. The central question is: <i>Can we automatically choose a camera trajectory that preserves perceptually useful depth while limiting estimated rendering artifacts?</i> We frame the goal as a constrained choice rather than asking an inpainting model to reconstruct unknowable hidden textures.'),
     H('2. Related work'),
     P('Middlebury 2014 provides paired rectified stereo photographs, per-pixel ground-truth disparities, and camera calibration [1]. Depth Anything V2 provides monocular relative depth estimates and enables the RGB-only pathway [2]. Shih et al. investigate context-aware layered depth inpainting for 3D photography [3]. Our scope is deliberately narrower: visibility-aware splatting and motion selection, without claiming a new inpainting model or metrically complete geometry.'),
     Image(str(OUT/'single_scene_triptych.png'),width=520,height=121),
     Paragraph('Figure 1. Synthetic Twilight Terrace. Left to right: input, fixed pose, and artifact-constrained pose. Not Middlebury data.',styles['PaperCaption']),PageBreak()])
    story.extend([H('3. Method'),
     P('<b>Input and reprojection.</b> Given RGB image I(x,y) and positive disparity d(x,y), horizontal camera parameter p shifts each pixel to x\u2032 = x \u2212 p d(x,y), y\u2032=y. For calibrated Middlebury pairs, p=1 approximates the left-to-right camera translation; resizing an image also multiplies pixel disparity by the resize ratio. For ordinary photos, a pretrained depth model produces relative values that are normalized to an artistic shift range rather than metric stereo disparities.'),
     P('<b>Visibility-aware synthesis.</b> We forward-splat two neighboring horizontal pixels with bilinear weights and resolve overlapping samples by retaining the largest disparity (nearest surface). We accumulate compatible samples, identify missing destination pixels, and apply Telea image inpainting to holes. Our simple fill works for small gaps but cannot faithfully reconstruct large unseen regions.'),
     P('<b>Disocclusion-aware path selection.</b> For each of 21 candidate camera positions 0 \u2264 p \u2264 1, we project the disparity map to estimate occupancy, remove single-pixel sampling noise, and measure H(p), the fraction of still-uncovered pixels. We estimate A(p), the fraction of high-disparity-gradient neighborhood pixels that are uncovered. The depth-differential parallax magnitude is P(p) = |p| (d90 \u2212 d10), where d90 and d10 are the scene\u2019s 90th and 10th percentile disparity values.'),
     P('We select p* = argmax P(p) over candidate poses satisfying H(p) \u2264 0.04 and A(p) \u2264 0.21. If no positive pose satisfies the budgets, we choose the zero-motion fallback. The 4%/21% limits are engineering choices, not perceptual thresholds established by a user study. A loopable trajectory uses p(t) = (p*/2) [1 \u2212 cos(2\u03c0t)]; the baseline substitutes p*=1. This one-dimensional planning is intentionally appropriate to the calibrated stereo camera axis.'),
     H('4. Implementation and reproducibility'),
     P('Python/NumPy handles scene loading and pose scoring; an optional Numba JIT z-buffered splatter renders frames; OpenCV fills disocclusions; scikit-image computes same-pose reference metrics. A framework-free HTML/JavaScript gallery scrubs the exported frames. The project includes a <b>Middlebury official-data downloader</b>, PFM reader, exact right-reference comparison at pose 1, an optional Depth Anything V2 RGB-only script, and unit tests. The oracle-depth and RGB-only pathways are labeled separately in project documentation.'),
     H('5. Experimental design'),
     P('The primary quantitative comparison is between fixed p=1 and optimized p*, reporting parallax, occupancy holes, and holes near depth boundaries at their respective endpoints. This is a comparison of <i>trajectory selection under budgets</i>. The secondary benchmark compares a synthesized image at the calibrated right-camera pose p=1 against the actual right view, using PSNR/SSIM and image error; these measures cannot fairly compare p* against a different reference pose. Proposed real-data scenes are Adirondack, Jadeplant, and Recycle from Middlebury 2014. Synthetic integration scenes have true paired views generated independently from latent layers.'),
     PageBreak()])
    table=[['Synthetic scene','Fixed p','Adaptive p*','H fixed','H adaptive','P adaptive']]
    for s in scenes:
        table.append([s['name'],f"{s['fixed']['pose']:.2f}",f"{s['optimized']['pose']:.2f}",
                      f"{s['fixed']['hole_fraction']*100:.2f}%",f"{s['optimized']['hole_fraction']*100:.2f}%",f"{s['optimized']['parallax_px']:.1f}px"])
    tbl=Table(table,colWidths=[142,56,62,70,79,73],hAlign='CENTER')
    tbl.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#17384e')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.whitesmoke,colors.white]),('GRID',(0,0),(-1,-1),.25,colors.HexColor('#d4e0e9')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('FONT',(0,0),(-1,-1),'Helvetica',8),('BOTTOMPADDING',(0,0),(-1,-1),9),('TOPPADDING',(0,0),(-1,-1),9)]))
    story.extend([H('6. Verified synthetic results'),
     P('All numbers in this section come from the three <b>procedural</b> test fixtures. They verify that the planned risk constraints are applied and that the animation pipeline runs. They do not establish generalization to photographed scenes.'),tbl,
     Spacer(1,10),
     Paragraph('Table 1. Candidate optimization on generated test scenes; H is the occupancy-derived missing-pixel fraction. Fixed camera motion uses p=1.0.',styles['PaperCaption']),
     Image(str(OUT/'pose_tradeoff.png'),width=511,height=168),
     Paragraph('Figure 2. Twilight Terrace: increasing camera displacement raises depth parallax but also increases disocclusion. The selected endpoint satisfies the prescribed risk budgets.',styles['PaperCaption']),
     H('7. Same-pose synthetic stereo reconstruction'),
     P('At p=1, the rendered images are compared with independently generated right views. Twilight Terrace: PSNR 20.14 dB, SSIM 0.834; Riverside Garden: 20.31 dB, 0.835; Rose City: 18.90 dB, 0.835. This is a renderer sanity check using perfect source disparity and deliberately stylized procedural scenes. Errors arise primarily from unobserved content, subpixel splatting, and inpainting. Since the optimized p* is smaller, it would be invalid to claim its right-view PSNR improves using the p=1 target.'),
     H('8. Failure cases and ablation design'),
     P('Potential failures include thin structures, large foreground occluders, erroneous depth boundaries, inpainting hallucinations, and almost-constant-depth scenes where parallax cannot be made compelling. Planned ablations on the official dataset include ground-truth vs predicted depth, inpainting on/off, different hole budgets, and boundary penalty on/off. A prospective blinded user study will assess perceived naturalness and sense of depth; no preference results are asserted here.'),
     PageBreak()])
    story.extend([H('9. Real-world evaluation protocol'),
     P('<b>Data:</b> Download training scenes Adirondack, Jadeplant, and Recycle from the official Middlebury 2014 site using the included script; save im0.png, im1.png, disp0.pfm, and calib.txt. Resize both images identically and scale disparity in pixel units. Use ground-truth disparity to isolate renderer behavior. Then run Depth Anything V2 on im0.png and label this as the single-image estimated-depth configuration.'),
     P('<b>Measurements:</b> Produce per-scene charts of candidate parallax P(p), missing fraction H(p), edge risk A(p), and fixed vs selected endpoint. Report visibility masks and animation closeups. Reproject at the calibrated stereo pose and compare to im1 for per-scene PSNR and SSIM, on the full image and source-supported region. Monocular depth lacks metric scale; explicitly document any disparity scaling used to make it comparable to the calibrated benchmark.'),
     P('<b>Human study:</b> For at least ten participants, randomize fixed and optimized animation ordering, blind the method labels, and ask which looks more natural and which communicates more 3D depth. Record both outcomes: the adaptive trajectory can trade away dramatic depth effects to reduce visual defects. Without that evaluation, automated hole-rate improvements do not justify claims about subjective preference.'),
     H('10. Limitations and interpretation'),
     P('We do not recover hidden scene geometry, true unseen textures, or full 6-DoF motion. Our browser viewer displays pre-rendered samples on a one-axis trajectory. The risk metrics are image-space heuristics, sensitive to disparity errors and chosen budgets. The fixed-versus-adaptive comparison has different pose amplitudes by design, so it demonstrates controllable tradeoffs rather than an intrinsic superiority of one renderer at the same viewpoint. This is a research prototype, not a fully validated solution to single-image novel-view synthesis.'),
     H('11. Conclusion'),
     P('The implemented renderer, optimizer, and interactive artifact show that a photograph can be turned into a smooth parallax animation and that the virtual camera amplitude can be selected using explicit image-space constraints. Synthetic tests confirm expected direction of the risk/depth tradeoff. The critical remaining scientific step is validating the model and the chosen thresholds on real Middlebury scenes and in a blinded viewing study.'),
     H('References'),
     S('[1] Scharstein et al. Middlebury 2014 Stereo Datasets. https://vision.middlebury.edu/stereo/data/scenes2014/'),
     S('[2] Yang et al. Depth Anything V2. NeurIPS 2024. https://github.com/DepthAnything/Depth-Anything-V2'),
     S('[3] Shih et al. 3D Photography Using Context-Aware Layered Depth Inpainting. CVPR 2020. https://shihmengli.github.io/3D-Photo-Inpainting/'),
     S('[4] OpenCV. Image inpainting, Telea method. https://docs.opencv.org/4.x/df/d3d/tutorial_py_inpainting.html'),
     S('Source code, exact synthetic metrics, and reconstruction settings are included in the accompanying repository.\n\nStatus: verified synthetic proof-of-concept; download-dependent Middlebury evaluations not yet run.')])
    def footer(canv,doc):
        canv.saveState();canv.setStrokeColor(colors.HexColor('#e1e8ef'));canv.line(45,36,letter[0]-45,36)
        canv.setFont('Helvetica',8);canv.setFillColor(colors.HexColor('#6c7c8c'))
        canv.drawString(45,24,'Holographic Postcards  •  CS180/280A research prototype')
        canv.drawRightString(letter[0]-45,24,str(doc.page))
        canv.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)

NAVY=RGBColor(10,18,31); DARK=RGBColor(22,35,54); CYAN=RGBColor(110,234,217); WHITE=RGBColor(244,248,255); MUTED=RGBColor(174,191,208)
def textslide(slide,x,y,w,h,txt,size=22,bold=False,color=WHITE):
    sh=slide.shapes.add_textbox(Inches(x),Inches(y), Inches(w),Inches(h))
    tf=sh.text_frame;tf.word_wrap=True;tf.text=txt
    for p in tf.paragraphs:
        p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=color
    return sh

def add_photo(slide,path,x,y,w,h):
    # In this deck all images use common 700:440 aspect.
    slide.shapes.add_picture(str(path), Inches(x), Inches(y),width=Inches(w),height=Inches(h))

def slidebase(prs,title=None,kicker=None):
    sl=prs.slides.add_slide(prs.slide_layouts[6]);sl.background.fill.solid();sl.background.fill.fore_color.rgb=NAVY
    if kicker:textslide(sl,.6,.28,12,.3,kicker.upper(),12,True,CYAN)
    if title:textslide(sl,.6,.8,12,1,title,30,True)
    return sl

def presentation():
    prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
    scene=scenes[0];assets=ROOT/'site'/'assets'/scene['id']
    sl=slidebase(prs,kicker='CS180/280A • final project')
    textslide(sl,.65,1.05,11,1.3,'Holographic Postcards',48,True)
    textslide(sl,.68,2.25,11,1.1,'Move through a single photograph—without making it fall apart.',26,False,CYAN)
    add_photo(sl,assets/'optimized_peak.jpg',6.65,3.38,5.8,3.65)
    textslide(sl,.72,4.0,5.4,2.0,'A 2.5D photo renderer + an artifact-aware virtual camera planner.\nSynthetic prototype completed. Real-data validation planned.',20)
    sl=slidebase(prs,'The problem: moving uncovers the unseen','01 • motivation')
    add_photo(sl,assets/'original.jpg',.65,2,5.7,3.6);add_photo(sl,assets/'fixed_holes.jpg',6.95,2,5.7,3.6)
    textslide(sl,.65,5.85,11.5,.8,'New viewpoints reveal missing background pixels and depth-boundary artifacts.',21,False,CYAN)
    sl=slidebase(prs,'One photograph → an interactive postcard','02 • pipeline')
    add_photo(sl,assets/'original.jpg',.7,2,3.65,2.3)
    add_photo(sl,assets/'depth.jpg',4.85,2,3.65,2.3)
    add_photo(sl,assets/'optimized_peak.jpg',9,2,3.65,2.3)
    for x,t in [(.75,'1. Input RGB'),(4.9,'2. Depth / disparity'),(9.05,'3. New viewpoint')]:textslide(sl,x,4.5,3.65,.45,t,20,True)
    textslide(sl,.9,5.57,11.5,.75,'Visibility-aware forward splatting → fill disocclusions → optimize camera motion.',23,False,CYAN)
    sl=slidebase(prs,'Our contribution: optimize the camera, not the pixels','03 • artifact-aware planning')
    add_photo(sl,OUT/'pose_tradeoff.png',.7,1.7,8.6,3.55)
    textslide(sl,9.7,1.95,3.0,3.0,'MAXIMIZE\nDepth parallax\n\nSUBJECT TO\n≤ 4% holes\n≤ 21% edge holes',21,True,CYAN)
    textslide(sl,.83,5.55,11.7,.75,'Search 21 camera positions, select the largest feasible excursion, animate with cosine easing.',21)
    sl=slidebase(prs,'Verified results on synthetic test scenes','04 • quantitative checks')
    headings=['Scene','Full-pose holes','Adaptive-pose holes','Adaptive pose']
    xs=[.8,4.2,7.55,10.5]
    for x,h in zip(xs,headings):textslide(sl,x,1.7,3,.5,h,16,True,CYAN)
    for k,s in enumerate(scenes):
        y=2.48+k*.86
        vals=[s['name'],f"{s['fixed']['hole_fraction']*100:.1f}%",f"{s['optimized']['hole_fraction']*100:.1f}%",f"{s['optimized']['pose']:.2f}×"]
        for x,v in zip(xs,vals):textslide(sl,x,y,3,.48,v,20,False,WHITE)
    textslide(sl,.8,5.7,11.75,.84,'A smaller camera range reduces missing pixels; it does not prove better reconstruction at the same pose.',20,False,MUTED)
    sl=slidebase(prs,'What we can and cannot claim','05 • evaluation')
    textslide(sl,.85,1.75,5.5,3.8,'DONE\n• Rendered two-view synthetic fixtures\n• Unit tests and browser gallery\n• Hole and edge-risk measurements\n• Same-pose synthetic PSNR / SSIM',22)
    textslide(sl,7,1.75,5.5,4.3,'NEXT ON MIDDLEBURY\n• Adirondack, Jadeplant, Recycle\n• Oracle vs predicted depth\n• Real-stereo reference comparison\n• Viewer-preference experiment',22)
    textslide(sl,.85,6.28,12,.4,'Official data are not bundled; reproducible downloader + evaluation commands are included.',16,False,CYAN)
    sl=slidebase(prs,'The takeaway','06 • conclusion')
    add_photo(sl,assets/'optimized_peak.jpg',6.35,1.85,6.3,4)
    textslide(sl,.83,2.1,5.1,3.0,'The most convincing 3D photo is not always the one with the largest camera motion.',28,True)
    textslide(sl,.85,6.30,11,.55,'Try the interactive gallery → test the same method on official Middlebury scenes.',20,False,CYAN)
    prs.save(OUT/'Holographic_Postcards_Presentation.pptx')

if __name__=='__main__':
    chart();collage();report();presentation()
    print('Created paper, slides, analysis chart, and comparison gallery in outputs/')
