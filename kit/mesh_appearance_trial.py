"""Deterministic public 09A.17 procedural color-detail benchmark."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mesh_appearance import mesh, refine, paint, Guide, digest, audit


def cube():
    v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,.5],[1,0,.5],[1,1,.5],[0,1,.5]],float)
    f=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
    return mesh(v,f,np.full_like(v,.35))


def truth(x,y,case):
    # Construct the reference from a mathematical field, not from a private model.
    c=np.full(x.shape+(3,),.35);inside=(x>.12)&(x<.88)&(y>.12)&(y<.88)
    if case=='rings':
        r=np.hypot(x-.5,y-.5);ind=np.floor(r*11).astype(int)%2==0
    elif case=='bands':ind=np.sin((x+.45*y)*30)>0
    else:ind=(np.floor(x*9).astype(int)+np.floor(y*9).astype(int))%2==0
    c[inside & ind]=[.13,.73,.86];c[inside & ~ind]=[.91,.48,.14];return c


def target(n,scale,centre,case):
    yy,xx=np.indices((n,n),float);x=(xx+.5-centre[0])/scale;y=(yy+.5-centre[1])/scale
    return truth(x,y,case),(x>=0)&(x<=1)&(y>=0)&(y<=1)


def independent_front(m,n,scale,centre):
    # Independent triangle interpolation at output pixel centres. No use of brush
    # projections or visibility decisions. Front plane only for this fixture.
    p=m.positions;rgb=np.full((n,n,3),.89);hit=np.zeros((n,n),bool)
    for f in m.faces[np.all(np.isclose(p[m.faces,2],.5),axis=1)]:
        t=p[f,:2]*scale+centre;a=t[1]-t[0];b=t[2]-t[0];det=a[0]*b[1]-a[1]*b[0]
        lo=np.maximum(np.floor(t.min(0)).astype(int),0);hi=np.minimum(np.ceil(t.max(0)).astype(int),n)
        yy,xx=np.mgrid[lo[1]:hi[1],lo[0]:hi[0]];u=xx+.5-t[0,0];v=yy+.5-t[0,1]
        s=(u*b[1]-v*b[0])/det;r=(a[0]*v-a[1]*u)/det;ok=(s>=-1e-10)&(r>=-1e-10)&(s+r<=1+1e-10)
        rgb[yy[ok],xx[ok]]=(1-s[ok,None]-r[ok,None])*m.rgb[f[0]]+s[ok,None]*m.rgb[f[1]]+r[ok,None]*m.rgb[f[2]];hit[yy[ok],xx[ok]]=True
    return rgb,hit


def run():
    old=cube();sel=np.all(np.isclose(old.positions[old.faces,2],.5),axis=1)
    rd=refine(old,sel,.045,face_budget=30000);fine=rd.after
    rows=[];images=[]
    for case in ['rings','bands','checker']:
        # Actual paint input uses one explicit registered view. Scoring uses a
        # different pixel sampling grid rather than the guide's own pixel centres.
        im,valid=target(160,128,(16,16),case)
        g=Guide(case,im,valid,(0,0,0),(1,0,0),(0,1,0),(0,0,1),128,(16,16))
        coarse=paint(old,np.isclose(old.positions[:,2],.5),[g]);dense=paint(fine,np.isclose(fine.positions[:,2],.5),[g])
        ref,mask=target(177,149.3,(13.7,14.2),case);ref[~mask]=.89
        panels=[ref];errs=[]
        for m in [old,coarse.after,dense.after]:
            img,hit=independent_front(m,177,149.3,(13.7,14.2));assert np.array_equal(hit,mask)
            errs.append(float(np.abs(img[mask]-ref[mask]).mean()));panels.append(img)
        assert errs[2]<errs[0] and errs[2]<errs[1]
        assert np.array_equal(dense.after.positions,fine.positions) and np.array_equal(dense.after.faces,fine.faces)
        assert digest(dense.rollback(dense.after))==digest(fine) and digest(rd.rollback(fine))==digest(old)
        rows.append(dict(case=case,heldout_rgb_mae_original=errs[0],heldout_rgb_mae_coarse_paint=errs[1],heldout_rgb_mae_refined_paint=errs[2],source_triangles=len(old.faces),refined_triangles=len(fine.faces),paint=dense.report,refined_hash=dense.after_hash,mask_iou=1.0,rollback_exact=True))
        images.append((case,panels))
    return dict(protocol='three procedural color fields, independently sampled front-plane grid; not novel-angle or natural image validation',source_hash=digest(old),refinement=rd.report,cases=rows),images


def sheet(rows,path):
    w,h=1000,815;im=Image.new('RGB',(w,h),'#172a38');d=ImageDraw.Draw(im);font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    def ft(n):return ImageFont.truetype(font,n)
    d.text((22,15),'Local refinement + RGB brush',font=ft(32),fill='white')
    d.text((22,54),'Three procedural surfaces • identical geometry, different color detail',font=ft(18),fill='#c4d8e2')
    for i,label in enumerate(['Reference','Original','Coarse paint','Refined + paint']):d.text((22+i*244,95),label,font=ft(18),fill='white')
    for i,(case,panels) in enumerate(rows):
        yy=130+i*225;d.text((22,yy),case.capitalize(),font=ft(19),fill='#a8cde0')
        for k,a in enumerate(panels):
            pic=Image.fromarray(np.round(np.clip(a,0,1)*255).astype('u1')).resize((215,192),Image.Resampling.NEAREST);im.paste(pic,(22+k*244,yy+27))
    im.save(path)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('output',type=Path);args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    data,rows=run();(args.output/'measurements.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n');sheet(rows,args.output/'comparison.png')


if __name__=='__main__':main()
