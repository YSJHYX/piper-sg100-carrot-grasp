"""Continuous SG100 material masks and normal repair for visual-only replay.

Material edges are sampled in UV space instead of classifying entire triangles.
No vertex positions, triangle topology, joints, or collision data are modified.
"""
import hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def apply_hand_material(stage, prim, body):
    from PIL import Image, ImageDraw
    import trimesh
    from pxr import UsdGeom, UsdShade, Sdf, Gf, Vt
    mesh=UsdGeom.Mesh(prim)
    points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
    faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=int).reshape(-1,3)
    # Weld only in a temporary copy to compute normals across STL triangle seams.
    normal_mesh=trimesh.Trimesh(points.copy(),faces.copy(),process=False)
    normal_mesh.merge_vertices()
    smooth=trimesh.graph.smooth_shade(normal_mesh,angle=np.deg2rad(40),facet_minarea=None)
    components=smooth.metadata.get('original_components')
    normals=np.empty((len(faces),3,3))
    if components is not None:
        order=np.concatenate(components)
        if len(order)!=len(faces): raise RuntimeError('Normal repair changed face count')
        normals[order]=smooth.vertex_normals[smooth.faces]
    else:
        normals=normal_mesh.vertex_normals[normal_mesh.faces]
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in normals.reshape(-1,3)]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateSubdivisionSchemeAttr('none')
    # Planar UVs produce continuous rectangular insets even across large STL faces.
    axes=[0,2] if body=='SG100' else [0,1]
    plane=points[:,axes];lo=plane.min(0);span=np.maximum(plane.max(0)-lo,1e-8)
    uv=(plane-lo)/span
    st=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,
                                              UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(*v) for v in uv[faces].reshape(-1,2)]))
    key=body+'_'+hashlib.sha256(np.round(np.r_[lo,span],6).tobytes()).hexdigest()[:8]
    directory=ROOT/'assets/textures/sg100_appearance';directory.mkdir(parents=True,exist_ok=True)
    color_path=directory/(key+'_color.png');orm_path=directory/(key+'_rough_metal.png')
    n=768
    mask_image=Image.new('L',(n,n),0);draw=ImageDraw.Draw(mask_image)
    if body=='SG100':
        limits=(-.036,.036,.012,.102);radius=.008
    elif body.endswith('link3') or body=='middle_link2':
        limits=(lo[0]+.001,lo[0]+span[0]-.001,.021,lo[1]+span[1]+.005);radius=.005
    elif body in ('index_link2','little_link2','middle_link1','thumb_link2'):
        limits=(lo[0]+.004,lo[0]+span[0]-.004,.016,.048);radius=.002
    else:
        limits=None
    if limits:
        x0,x1,y0,y1=limits
        rect=[(x0-lo[0])/span[0]*(n-1),(1-(y1-lo[1])/span[1])*(n-1),
              (x1-lo[0])/span[0]*(n-1),(1-(y0-lo[1])/span[1])*(n-1)]
        draw.rounded_rectangle(rect,radius=radius/min(span)*(n-1),fill=255)
    mask=np.asarray(mask_image,dtype=float)/255
    yy,xx=np.indices((n,n))
    # Fine woven rubber pattern, enclosed by continuous silver rails/collars.
    tread=((xx//5+yy//5)%2)*3.+((xx%5==0)|(yy%5==0))*3.
    black=np.stack([17+tread,19+tread,21+tread],axis=-1)
    silver=np.array([193,199,205])
    color=np.uint8(np.clip(silver*(1-mask[:,:,None])+black*mask[:,:,None],0,255))
    rough=np.uint8((.32*(1-mask)+.88*mask)*255)
    metal=np.uint8(.85*(1-mask)*255)
    Image.fromarray(color).save(color_path)
    Image.fromarray(np.stack([rough,metal,np.zeros_like(metal)],-1)).save(orm_path)
    mat_path='/World/Appearance/HandMaterials/'+key
    mat=UsdShade.Material.Define(stage,mat_path)
    shader=UsdShade.Shader.Define(stage,mat_path+'/Surface');shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    reader=UsdShade.Shader.Define(stage,mat_path+'/UV');reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    for name,path,space in [('Color',color_path,'sRGB'),('RoughMetal',orm_path,'raw')]:
        tex=UsdShade.Shader.Define(stage,mat_path+'/'+name);tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(path)))
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set(space)
        for axis in ('S','T'):tex.CreateInput('wrap'+axis,Sdf.ValueTypeNames.Token).Set('clamp')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
        if name=='Color':
            tex.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
            shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
        else:
            for channel in ('r','g'):tex.CreateOutput(channel,Sdf.ValueTypeNames.Float)
            shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(),'r')
            shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(),'g')
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    for child in list(prim.GetChildren()):
        if child.GetTypeName()=='GeomSubset':stage.RemovePrim(child.GetPath())
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
