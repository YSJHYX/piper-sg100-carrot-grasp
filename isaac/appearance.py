"""Optional visual-only appearance overlays for recorded-scene previews.

Does not save the source stage or modify joints, collision geometry or poses.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def kitchen_preview(stage):
    from pxr import UsdGeom, UsdShade, UsdLux, Sdf, Gf, Vt

    def material(name, rgb, roughness, metal=0., texture=None):
        path='/World/Appearance/'+name
        mat=UsdShade.Material.Define(stage,path)
        shader=UsdShade.Shader.Define(stage,path+'/Surface')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(metal)
        if texture:
            reader=UsdShade.Shader.Define(stage,path+'/UV')
            reader.CreateIdAttr('UsdPrimvarReader_float2')
            reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
            reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
            tex=UsdShade.Shader.Define(stage,path+'/Texture')
            tex.CreateIdAttr('UsdUVTexture')
            tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
            tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
            tex.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat')
            tex.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
            tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
            tex.CreateOutput('rgb',Sdf.ValueTypeNames.Float3)
            shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        return mat

    silver=material('SG100Silver',(.64,.67,.70),.23,.90)
    rubber=material('SG100BlackRubber',(.012,.015,.018),.88)
    orange=material('OrangeTray',(.95,.20,.018),.48)
    whitewood=material('WhiteWood',(.85,.84,.80),.62,
                       texture=ROOT/'assets/textures/white_wood_color.jpg')
    floor_material=material('KitchenFloor',(.50,.48,.43),.82,
                            texture=ROOT/'assets/textures/kitchen_floor_tile.png')
    count=0
    for prim in list(stage.Traverse()):
        if prim.GetTypeName()!='Mesh': continue
        path=str(prim.GetPath())
        binding=UsdShade.MaterialBindingAPI.Apply(prim)
        if path=='/World/Table':
            table=UsdGeom.Mesh(prim)
            vertices=np.asarray(table.GetPointsAttr().Get(),dtype=float).copy()
            center=(vertices.min(0)+vertices.max(0))/2
            spans=vertices.max(0)-vertices.min(0)
            vertices[:,0]=center[0]+(vertices[:,0]-center[0])*1.4/spans[0]
            vertices[:,1]=center[1]+(vertices[:,1]-center[1])*.95/spans[1]
            table.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*v) for v in vertices]))
            binding.Bind(whitewood, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        elif path.startswith('/World/TrayBody/') and '/collision_' not in path:
            binding.Bind(orange, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        elif ('/SG100/' in path or '/SG100Bodies/' in path) and '/geom_' in path:
            from isaac.hand_appearance import apply_hand_material
            apply_hand_material(stage,prim,prim.GetParent().GetName())
            count+=1
        elif '/SG100/spacer' in path:
            binding.Bind(rubber)
    # Visual table supports follow the saved tabletop's measured world bounds.
    # These preview meshes carry no collision or rigid-body APIs.
    bounds=UsdGeom.BBoxCache(0.,[UsdGeom.Tokens.default_]).ComputeWorldBound(
        stage.GetPrimAtPath('/World/Table')).ComputeAlignedRange()
    lo,hi=np.array(bounds.GetMin()),np.array(bounds.GetMax())
    width=.065
    inset=.085
    bottom=0.
    height=float(lo[2]-bottom)
    if height <= 0: raise ValueError('Table underside must be above the floor')
    leg_paths=[]
    for i,x in enumerate((lo[0]+inset,hi[0]-inset)):
        for j,y in enumerate((lo[1]+inset,hi[1]-inset)):
            path=f'/World/Appearance/TableLegs/Leg_{i}_{j}'
            mesh=UsdGeom.Mesh.Define(stage,path)
            vertices=[(a*width/2,b*width/2,c*height/2)
                      for c in (-1,1) for b in (-1,1) for a in (-1,1)]
            mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in vertices]))
            mesh.CreateFaceVertexCountsAttr([4]*6)
            mesh.CreateFaceVertexIndicesAttr([0,2,3,1,4,5,7,6,0,1,5,4,2,6,7,3,0,4,6,2,1,3,7,5])
            mesh.CreateSubdivisionSchemeAttr('none')
            uv=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,
                                                      UsdGeom.Tokens.faceVarying)
            uv.Set(Vt.Vec2fArray([Gf.Vec2f(*v) for v in [(0,0),(.2,0),(.2,2),(0,2)]*6]))
            xf=UsdGeom.Xformable(mesh);xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(float(x),float(y),bottom+height/2))
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(whitewood)
            leg_paths.append(path)
    # A single measured 3D room replaces the incompatible panoramic backdrop.
    def box(name,center,size,mat):
        cube=UsdGeom.Cube.Define(stage,'/World/Appearance/Room/'+name)
        cube.CreateSizeAttr(1.)
        xf=UsdGeom.Xformable(cube);xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*center));xf.AddScaleOp().Set(Gf.Vec3f(*size))
        uv=UsdGeom.PrimvarsAPI(cube).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,
                                                 UsdGeom.Tokens.faceVarying)
        uv.Set(Vt.Vec2fArray([Gf.Vec2f(*v) for v in [(0,0),(1,0),(1,1),(0,1)]*6]))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
        return cube

    def cylinder(name,center,radius,height,mat,axis='Z'):
        shape=UsdGeom.Cylinder.Define(stage,'/World/Appearance/Room/'+name)
        shape.CreateRadiusAttr(radius);shape.CreateHeightAttr(height);shape.CreateAxisAttr(axis)
        xf=UsdGeom.Xformable(shape);xf.ClearXformOpOrder();xf.AddTranslateOp().Set(Gf.Vec3d(*center))
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)

    wall=material('WarmWhiteWall',(.78,.77,.72),.86)
    cabinet=material('SageCabinet',(.30,.38,.34),.58)
    upper=material('UpperCabinet',(.76,.74,.68),.55)
    counter=material('StoneCounter',(.62,.61,.56),.48)
    dark=material('ApplianceGlass',(.018,.025,.029),.26,.15)
    steel=material('ApplianceSteel',(.48,.51,.54),.32,.72)
    grout=material('Grout',(.39,.39,.35),.9)
    # 5.0 x 5.2 x 2.7 m room, all geometry uses metres and Z up.
    ground=stage.GetPrimAtPath('/World/Ground')
    if ground: UsdGeom.Imageable(ground).MakeInvisible()
    floor=box('Floor',(0.,.4,-.03),(5.,5.2,.06),floor_material)
    # Repeat the floor texture at 45 cm, rather than stretching one tile over the room.
    UsdGeom.PrimvarsAPI(floor).GetPrimvar('st').Set(Vt.Vec2fArray(
        [Gf.Vec2f(*v) for v in [(0,0),(5/.45,0),(5/.45,5.2/.45),(0,5.2/.45)]*6]))
    box('BackWall',(0.,-2.25,1.35),(5.1,.1,2.7),wall)
    box('LeftWall',(-2.55,.4,1.35),(.1,5.2,2.7),wall)
    box('RightWall',(2.55,.4,1.35),(.1,5.2,2.7),wall)
    box('FrontWall',(0.,3.05,1.35),(5.1,.1,2.7),wall)
    box('Ceiling',(0.,.4,2.75),(5.1,5.2,.1),wall)
    box('BackSkirting',(0.,-2.19,.055),(5.,.02,.11),upper)
    box('LeftSkirting',(-2.49,.4,.055),(.02,5.2,.11),upper)
    # Table aprons connect the legs to the underside without changing the recorded work height.
    for j,y in enumerate((lo[1]+inset,hi[1]-inset)):
        box(f'TableApronLong{j}',(0.,float(y),float(lo[2]-.045)),(1.23,.035,.09),whitewood)
    for i,x in enumerate((lo[0]+inset,hi[0]-inset)):
        box(f'TableApronShort{i}',(float(x),0.,float(lo[2]-.045)),(.035,.78,.09),whitewood)
    # Worktop at 0.90 m; 60 cm cabinet modules leave over 1 m circulation behind the table.
    for i in range(5):
        x=-1.5+i*.6
        box(f'CabinetBody{i}',(x,-1.88,.47),(.594,.6,.78),cabinet)
        box(f'CabinetDoor{i}',(x,-1.568,.47),(.566,.024,.74),cabinet)
        box(f'CabinetHandle{i}',(x,-1.541,.73),(.20,.022,.015),steel)
        box(f'UpperBody{i}',(x,-2.015,1.94),(.594,.34,.72),upper)
        box(f'UpperDoor{i}',(x,-1.834,1.94),(.566,.02,.69),upper)
        box(f'UpperHandle{i}',(x+.21,-1.815,1.70),(.012,.022,.13),steel)
    box('ToeKick',(-.3,-1.94,.055),(3.,.48,.11),dark)
    box('Countertop',(-.3,-1.87,.875),(3.08,.66,.05),counter)
    box('Backsplash',(-.3,-2.185,1.235),(3.08,.025,.65),upper)
    for i in range(11):
        box(f'BacksplashGroutV{i}',(-1.8+i*.3,-2.168,1.235),(.002,.003,.65),grout)
    for i in range(3):
        box(f'BacksplashGroutH{i}',(-.3,-2.167,.91+i*.22),(3.08,.003,.002),grout)
    # Fridge, oven, burners, and sink give scale cues in the same camera projection.
    box('Fridge',(1.78,-1.84,1.01),(.76,.68,2.02),steel)
    box('FridgeLowerDoor',(1.78,-1.488,.39),(.72,.025,.68),upper)
    box('FridgeUpperDoor',(1.78,-1.488,1.36),(.72,.025,1.20),upper)
    box('FridgeLowerHandle',(1.51,-1.454,.53),(.024,.04,.31),steel)
    box('FridgeUpperHandle',(1.51,-1.454,1.1),(.024,.04,.47),steel)
    box('OvenGlass',(.3,-1.547,.43),(.51,.012,.43),dark)
    box('OvenHandle',(.3,-1.521,.69),(.36,.035,.023),steel)
    box('Cooktop',(.3,-1.87,.908),(.57,.48,.016),dark)
    for i,x in enumerate((.15,.45)):
        for j,y in enumerate((-1.99,-1.75)):
            cylinder(f'BurnerRing{i}{j}',(x,y,.922),.071,.008,steel)
            cylinder(f'Burner{i}{j}',(x,y,.928),.058,.009,dark)
    box('SinkWell',(-.9,-1.86,.903),(.43,.37,.007),dark)
    for i,x in enumerate((-1.13,-.67)):
        box(f'SinkRimX{i}',(x,-1.86,.909),(.023,.40,.014),steel)
    for i,y in enumerate((-2.06,-1.66)):
        box(f'SinkRimY{i}',(-.9,y,.909),(.48,.023,.014),steel)
    cylinder('TapStem',(-.9,-2.10,1.025),.014,.25,steel)
    cylinder('TapSpout',(-.9,-1.99,1.145),.014,.22,steel,'Y')
    cylinder('TapNozzle',(-.9,-1.88,1.115),.015,.06,steel)
    # A framed window and broad neutral lights remove the previous HDRI's orange cast.
    glass=material('WindowDaylight',(.70,.81,.86),.35)
    box('Window',(-2.485,.1,1.7),(.025,1.5,1.05),glass)
    for i,y in enumerate((-.66,.1,.86)):
        box(f'WindowFrameV{i}',(-2.46,y,1.7),(.05,.04,1.12),upper)
    for i,z in enumerate((1.16,2.24)):
        box(f'WindowFrameH{i}',(-2.46,.1,z),(.05,1.56,.04),upper)
    dome=UsdLux.DomeLight.Define(stage,'/World/Dome')
    dome.CreateTextureFileAttr(Sdf.AssetPath(''))
    dome.CreateIntensityAttr(120.)
    dome.CreateColorAttr(Gf.Vec3f(.88,.94,1.))
    for name,position,rotation,intensity,width_l,height_l,color in (
        ('CeilingLight',(.2,.25,2.62),(0.,0.,0.),4500.,2.,1.5,(1.,.97,.92)),
        ('WindowLight',(-2.4,.1,1.8),(0.,-90.,0.),4500.,1.4,1.,(.88,.94,1.)),
        ('CameraFill',(1.5,1.4,2.35),(20.,-20.,0.),1500.,1.2,1.2,(1.,1.,1.))):
        light=UsdLux.RectLight.Define(stage,'/World/Appearance/'+name)
        light.CreateIntensityAttr(intensity);light.CreateWidthAttr(width_l);light.CreateHeightAttr(height_l)
        light.CreateColorAttr(Gf.Vec3f(*color))
        xf=UsdGeom.Xformable(light);xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*position));xf.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))
    sun=stage.GetPrimAtPath('/World/Sun')
    if sun:
        light=UsdLux.DistantLight(sun);light.CreateIntensityAttr(0.);light.CreateAngleAttr(12.)
    return dict(preset='kitchen_3d_metric_v2_continuous_hand',hand_meshes=count,table_legs=leg_paths,
                table_leg_height_m=height,table_leg_width_m=width,floor_top_z_m=0.,
                leg_bottom_z_m=bottom,
                table_size_m=[1.4,.95,float(hi[2]-lo[2])],table_top_z_m=float(hi[2]),
                room_size_m=[5.,5.2,2.7],counter_height_m=.9,
                table_to_cabinet_clearance_m=1.075,
                background='Procedural metric 3D kitchen; no photographic backplate',
                physics_recomputed=False,source_stage_saved=False)


def scale_task_assembly(stage, scale):
    """Uniform visual scaling about floor z=0; replay body transforms are handled by the caller.

    The kitchen stays metric and unchanged. Source trace and real robot dimensions remain unchanged.
    """
    if scale == 1.: return
    from pxr import UsdGeom, Gf
    paths=['/World/Table','/World/TrayBody','/World/Appearance/TableLegs']
    paths += [str(p.GetPath()) for p in stage.GetPrimAtPath('/World/Appearance/Room').GetChildren()
              if p.GetName().startswith('TableApron')]
    scaling=Gf.Matrix4d().SetScale(Gf.Vec3d(scale,scale,scale))
    for path in paths:
        prim=stage.GetPrimAtPath(path)
        if not prim: raise ValueError('Missing task appearance prim: '+path)
        xf=UsdGeom.Xformable(prim)
        matrix=xf.ComputeLocalToWorldTransform(0.)*scaling
        xf.ClearXformOpOrder();xf.SetResetXformStack(True)
        xf.AddTransformOp(opSuffix='visual_task_scale').Set(matrix)
