"""Carrot leaf shading on the original mesh; no geometry or physics changes."""
from functools import lru_cache
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REVISION='green_leaves_v2'

@lru_cache(maxsize=1)
def leaf_faces():
    import trimesh
    from PIL import Image
    mesh=trimesh.load(ROOT/'assets/objects/carrot_ati/scene.gltf',force='scene').to_mesh()
    uv=mesh.visual.uv[mesh.faces].mean(axis=1)
    image=np.asarray(Image.open(ROOT/'assets/objects/carrot_ati/textures/Material.001_baseColor.png').convert('RGB'))
    h,w=image.shape[:2]
    rgb=image[np.clip(((1-uv[:,1])*h).astype(int),0,h-1),np.clip((uv[:,0]*w).astype(int),0,w-1)].astype(float)
    green=(rgb[:,1]>1.05*rgb[:,0])&(rgb[:,1]>1.2*rgb[:,2])
    if not green.any():raise RuntimeError('Source UV texture has no identifiable leaf region')
    # The source leaf cluster is at +Y. Include its stems to avoid orange speckles.
    boundary=float(mesh.triangles_center[green,1].min())
    indices=np.flatnonzero(mesh.triangles_center[:,1]>=boundary)
    if not 0<len(indices)<len(mesh.faces):raise RuntimeError('Invalid leaf partition')
    return indices,mesh.faces.copy(),{'revision':REVISION,'leaf_faces':len(indices),'total_faces':len(mesh.faces),'source_leaf_boundary_y':boundary,'leaf_diffuse_linear_rgb':[0.055,0.36,0.045]}

def apply_carrot_appearance(stage,path='/World/Carrot'):
    from pxr import UsdGeom,UsdShade,Sdf,Gf
    mesh=UsdGeom.Mesh(stage.GetPrimAtPath(path));indices,faces,info=leaf_faces()
    if not mesh:raise RuntimeError('Carrot mesh not found')
    np.testing.assert_array_equal(np.asarray(mesh.GetFaceVertexIndicesAttr().Get()),faces.reshape(-1))
    matpath='/World/Looks/CarrotLeafGreen'
    material=UsdShade.Material.Define(stage,matpath)
    shader=UsdShade.Shader.Define(stage,matpath+'/shader');shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*info['leaf_diffuse_linear_rgb']))
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.7)
    shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    binding=UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    subset=binding.CreateMaterialBindSubset('green_leaves',indices.tolist(),UsdGeom.Tokens.face)
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
    UsdGeom.Subset.SetFamilyType(mesh,'materialBind',UsdGeom.Tokens.nonOverlapping)
    return info
