"""Offline, full-scene USD maps. This program never runs a path planner.

The source catalog is authoritative. XY scale is applied once to world vertices;
Z and robot dimensions remain unchanged. Open room doors are represented by
retracted leaves; stationary frames and walls are retained. Every decision is
recorded against a source prim. No convex hull of a room or furniture is used.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS', 'PXR_WORK_THREAD_LIMIT'):
    os.environ[_key] = '1'
import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import re
from pathlib import Path
import time
import traceback
import numpy as np
from numba import njit


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def below(path, parent):
    return path == parent or path.startswith(parent + '/')


def minimal_roots(paths):
    return sorted(p for p in set(paths) if not any(p != q and below(p, q) for q in paths))


@njit(cache=True)
def raster_triangles(triangles, raster, origin, resolution, value):
    """Conservative triangle/cell intersection via exact row-slab clipping.

    Includes vertical/degenerate XY projections. No center-point approximation,
    bounding-box filling, polygon union, or morphology of obstacle masks.
    """
    height, width = raster.shape
    for triangle in triangles:
        x = (triangle[:, 0] - origin[0]) / resolution
        y = (triangle[:, 1] - origin[1]) / resolution
        xlo, xhi, ylo, yhi = x.min(), x.max(), y.min(), y.max()
        first = max(0, int(math.floor(ylo - 1e-9)))
        last = min(height - 1, int(math.floor(yhi + 1e-9)))
        if xhi < 0 or xlo > width or first > last:
            continue
        for row in range(first, last + 1):
            left, right = math.inf, -math.inf
            for k in range(3):
                if row - 1e-9 <= y[k] <= row + 1 + 1e-9:
                    left, right = min(left, x[k]), max(right, x[k])
                j = (k + 1) % 3
                if abs(y[j] - y[k]) > 1e-15:
                    for boundary in (float(row), float(row + 1)):
                        if min(y[k], y[j]) <= boundary <= max(y[k], y[j]):
                            fraction = (boundary - y[k]) / (y[j] - y[k])
                            crossing = x[k] + fraction * (x[j] - x[k])
                            left, right = min(left, crossing), max(right, crossing)
            if left > right:
                continue
            begin = max(0, int(math.floor(left - 1e-9)))
            end = min(width - 1, int(math.floor(right + 1e-9)))
            for column in range(begin, end + 1):
                raster[row, column] = value


@njit(cache=True)
def clip_height_band(triangles, low, high):
    """Clip surfaces, not just their bounding Z interval, before XY projection.

    A lintel triangle can share a low vertex at a distant jamb. Projecting the
    entire triangle on interval overlap would close the actual doorway.
    """
    out=np.empty((len(triangles)*3,3,3),np.float64)
    count=0
    for triangle in triangles:
        vertices=np.empty((8,3),np.float64);vertices[:3]=triangle;n=3
        for side in range(2):
            level=low if side==0 else high
            result=np.empty((8,3),np.float64);m=0
            for i in range(n):
                previous=vertices[(i+n-1)%n];current=vertices[i]
                previous_in=previous[2]>=level if side==0 else previous[2]<=level
                current_in=current[2]>=level if side==0 else current[2]<=level
                if previous_in!=current_in:
                    fraction=(level-previous[2])/(current[2]-previous[2])
                    result[m]=previous+fraction*(current-previous);m+=1
                if current_in:result[m]=current;m+=1
            vertices=result;n=m
            if n<3:break
        for i in range(1,n-1):
            out[count,0]=vertices[0];out[count,1]=vertices[i];out[count,2]=vertices[i+1];count+=1
    return out[:count]


def triangulate(points, counts, indices, holes=()):
    """Vectorized triangles/quads; earcut for concave quads and n-gons."""
    import mapbox_earcut
    offsets = np.r_[0, np.cumsum(counts)]
    valid = np.ones(len(counts), bool)
    if len(holes):
        valid[np.asarray(holes, int)] = False
    result = []
    selection = np.flatnonzero((counts == 3) & valid)
    if len(selection):
        result.append(indices[offsets[selection, None] + np.arange(3)])
    selection = np.flatnonzero((counts == 4) & valid)
    if len(selection):
        q = indices[offsets[selection, None] + np.arange(4)]
        p = points[q]
        n0 = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n1 = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])
        normal = n0 + n1
        good = ((n0 * normal).sum(1) >= -1e-14) & ((n1 * normal).sum(1) >= -1e-14)
        result.extend([q[good][:, [0, 1, 2]], q[good][:, [0, 2, 3]]])
        # For a concave quadrilateral the alternate diagonal lies inside.
        result.extend([q[~good][:, [0, 1, 3]], q[~good][:, [1, 2, 3]]])
    for i in np.flatnonzero((counts > 4) & valid):
        ids = indices[offsets[i]:offsets[i + 1]]
        p = points[ids]
        normal = np.cross(p - p[0], np.roll(p, -1, axis=0) - p[0]).sum(0)
        axis = int(np.argmax(np.abs(normal)))
        if np.linalg.norm(normal) < 1e-15:
            # Zero-area authored polygon: retaining its edges is conservative.
            result.append(np.column_stack([np.full(len(ids)-2, ids[0]), ids[1:-1], ids[2:]]))
            continue
        projected = np.ascontiguousarray(np.delete(p, axis, axis=1), dtype=np.float64)
        faces = mapbox_earcut.triangulate_float64(projected, np.array([len(p)], np.uint32)).reshape(-1, 3)
        if not len(faces):
            raise ValueError('Cannot triangulate authored nondegenerate polygon')
        result.append(ids[faces])
    return np.concatenate(result).astype(np.int64) if result else np.empty((0, 3), np.int64)


def room_doors(stage, scene, bbox_cache):
    """Resolve architecture before joints: generic door labels occur on appliances."""
    from pxr import Usd, UsdGeom, UsdPhysics
    entities = {e['path']: e for e in scene['entities']}
    prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    root = scene['scene_prim_path']
    def label(p):
        return str(p.GetAttribute('semantic:label').Get() or '').lower().replace(' ', '_')
    def is_frame(p):
        # Some native static doors have no semantic annotations on components.
        # Preserve their separately authored frame, including this asset naming
        # convention, instead of deleting the entire catalogued door assembly.
        name=p.GetName().lower()
        return 'frame' in label(p) or bool(re.fullmatch(r'(?:sliding)?doorframe\d*',name)) or name.endswith('_door_frame')
    candidates = []
    for p in prims:
        text = label(p)
        path = str(p.GetPath())
        category = entities.get(path, {}).get('category')
        generic_root = text in ('door','room_doors','door_assemblies') and str(p.GetParent().GetPath()) == root
        explicit = category == 'door_room' and text not in ('door', 'doorframe', 'shower_door') and not text.endswith('_door_frame')
        partition = text in ('sliding_partition', 'sliding_room_door', 'hinged_room_door')
        if generic_root or explicit or partition:
            candidates.append(path)
    candidates = minimal_roots(candidates)
    leaves = {};fixed_bodies=set()
    joints = []
    for p in prims:
        if not (p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint)):
            continue
        moving = p.GetRelationship('physics:body1').GetTargets()
        fixed = p.GetRelationship('physics:body0').GetTargets()
        if len(moving) != 1:
            continue
        target = str(moving[0])
        assembly = next((r for r in candidates if below(target, r)), None)
        if assembly is None or any(below(str(f), target) for f in fixed):
            continue
        fixed_bodies.update(map(str,fixed))
        leaf = stage.GetPrimAtPath(target)
        if not leaf or 'frame' in label(leaf):
            continue
        leaves[target] = {'path': target, 'assembly': assembly, 'basis': 'authored_joint_body1', 'joint': str(p.GetPath())}
        joints.append(str(p.GetPath()))
    # Some imported sliding panels are static meshes, with no joint at all.
    for p in prims:
        path, text = str(p.GetPath()), label(p)
        assembly = next((r for r in candidates if below(path, r)), None)
        if assembly is None or any(below(path, r) or below(r, path) for r in leaves):
            continue
        is_panel = text == 'door' or text.startswith('fake_door') or text in ('sliding_door_panel','door_panel','room_door','hinged_furniture_front','sliding_furniture_front')
        if not is_panel or path == assembly or p.GetAttribute('semantic:role').Get() not in ('object','part'):
            continue
        if any(below(f,path) for f in fixed_bodies):continue
        descendants = list(Usd.PrimRange(p))
        if any(is_frame(q) for q in descendants):
            for child in p.GetChildren():
                if not re.fullmatch(r'door\d+',child.GetName().lower()) or any(is_frame(q) for q in Usd.PrimRange(child)):
                    continue
                cb=bbox_cache.ComputeWorldBound(child).ComputeAlignedBox()
                extent=np.asarray(cb.GetMax())-np.asarray(cb.GetMin())
                unit=UsdGeom.GetStageMetersPerUnit(stage)
                if extent[2]*unit>1.5 and min(extent[:2])*unit<.5:
                    cp=str(child.GetPath())
                    leaves[cp]={'path':cp,'assembly':path,'basis':'architectural_static_leaf_with_separate_named_frame'}
            continue
        b = bbox_cache.ComputeWorldBound(p).ComputeAlignedBox()
        extent = np.asarray(b.GetMax()) - np.asarray(b.GetMin())
        unit = UsdGeom.GetStageMetersPerUnit(stage)
        # Architectural panel, not a small handle/hinge or furniture front.
        if extent[2] * unit > 1.5 and min(extent[:2]) * unit < .5:
            leaves[path] = {'path': path, 'assembly': assembly, 'basis': 'architectural_context_and_explicit_static_door_panel'}
    roots = minimal_roots(list(leaves))
    return [leaves[p] for p in roots], candidates, joints


def author_flush_thresholds(overlay, original, edits, scene_root, unit, scale):
    """Apply measured sill edits to a derived USD, preserving tall frame faces.

    These are explicit open-door benchmark geometry changes, not a claim that
    the robot can climb the original sill. The original asset is never edited.
    """
    from pxr import UsdGeom, UsdPhysics, Vt
    for number, edit in enumerate(edits):
        source=UsdGeom.Mesh(original.GetPrimAtPath(edit['path']))
        target=UsdGeom.Mesh(overlay.OverridePrim(edit['path']))
        counts=np.asarray(source.GetFaceVertexCountsAttr().Get(),np.int64)
        indices=np.asarray(source.GetFaceVertexIndicesAttr().Get(),np.int64)
        keep=np.ones(len(counts),bool);keep[edit['removed_faces']]=False
        offsets=np.r_[0,np.cumsum(counts)]
        corners=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in np.flatnonzero(keep)]) if keep.any() else np.array([],int)
        target.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts[keep].tolist()))
        target.GetFaceVertexIndicesAttr().Set(Vt.IntArray(indices[corners].tolist()))
        normals=source.GetNormalsAttr().Get()
        if normals and source.GetNormalsInterpolation() in ('uniform','faceVarying'):
            mask=np.flatnonzero(keep) if source.GetNormalsInterpolation()=='uniform' else corners
            target.GetNormalsAttr().Set(type(normals)([normals[int(i)] for i in mask]))
        for pv in UsdGeom.PrimvarsAPI(source).GetPrimvars():
            if pv.GetInterpolation() not in ('uniform','faceVarying'):continue
            mask=np.flatnonzero(keep) if pv.GetInterpolation()=='uniform' else corners
            out=UsdGeom.PrimvarsAPI(target).GetPrimvar(pv.GetPrimvarName())
            if pv.IsIndexed():
                values=pv.GetIndices();out.SetIndices(Vt.IntArray([values[int(i)] for i in mask]))
            else:
                values=pv.Get()
                if values:out.Set(type(values)([values[int(i)] for i in mask]))
        remap={int(old):new for new,old in enumerate(np.flatnonzero(keep))}
        for child in source.GetPrim().GetChildren():
            if child.IsA(UsdGeom.Subset):
                subset=UsdGeom.Subset(overlay.OverridePrim(child.GetPath()))
                subset.GetIndicesAttr().Set([remap[int(i)] for i in subset.GetIndicesAttr().Get() if int(i) in remap])
        target.GetHoleIndicesAttr().Set([remap[int(i)] for i in source.GetHoleIndicesAttr().Get() or [] if int(i) in remap])
        UsdPhysics.MeshCollisionAPI.Apply(target.GetPrim()).CreateApproximationAttr('none')
        # Real, flush floor triangles at the former sill. No rectangular fill.
        vertices=np.asarray(edit.pop('_floor_triangles')).reshape(-1,3)
        vertices[:,:2]/=scale;vertices/=unit
        matrix=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(overlay.GetPrimAtPath(scene_root)))
        vertices=(np.c_[vertices,np.ones(len(vertices))]@np.linalg.inv(matrix))[:,:3]
        floor=UsdGeom.Mesh.Define(overlay,f'{scene_root}/NavigationOpenDoorThresholds/sill_{number:03d}')
        floor.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
        floor.CreateFaceVertexCountsAttr(Vt.IntArray([3]*(len(vertices)//3)))
        floor.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(len(vertices)))))
        floor.CreateSubdivisionSchemeAttr('none')
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(floor.GetPrim()).CreateApproximationAttr('none')
        edit['derived_floor_path']=str(floor.GetPath())


def scan(scene, output, robot_bounds, resolution, scale):
    from pxr import Usd, UsdGeom, UsdPhysics, Work, Sdf
    from scipy import ndimage
    Work.SetConcurrencyLimit(1)
    started = time.monotonic()
    directory = Path(output)/scene['id']
    directory.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.Open(scene['usd_path'])
    if not stage:
        raise ValueError('USD cannot be opened')
    unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    up = str(UsdGeom.GetStageUpAxis(stage))
    if up != 'Z':
        raise ValueError('Catalog contains non-Z-up scene: explicit conversion required')
    cache = UsdGeom.XformCache()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render','proxy'])
    leaves, assemblies, joints = room_doors(stage, scene, bbox)
    leaf_roots = [r['path'] for r in leaves]
    rugs = minimal_roots([e['path'] for e in scene['entities'] if e['category'] in ('carpet','rug','mat_carpet')])
    floor_roots = minimal_roots([e['path'] for e in scene['entities'] if e['category'] == 'floor'])
    wall_roots = minimal_roots([e['path'] for e in scene['entities'] if e['category'] == 'wall'])
    floor_bounds = []
    for root in floor_roots:
        prim = stage.GetPrimAtPath(root)
        if prim:
            b = bbox.ComputeWorldBound(prim).ComputeAlignedBox()
            if not b.IsEmpty(): floor_bounds.append([list(b.GetMin()),list(b.GetMax())])
    if not floor_bounds: raise ValueError('No actual authored floor')
    bounds = np.asarray(floor_bounds)*unit
    raw_bounds = [bounds[:,0].min(0).tolist(), bounds[:,1].max(0).tolist()]
    lo = np.floor((bounds[:,0,:2].min(0)*scale - .5)/resolution)*resolution
    hi = np.ceil((bounds[:,1,:2].max(0)*scale + .5)/resolution)*resolution
    size = np.rint((hi-lo)/resolution).astype(int)
    shape = (int(size[1]),int(size[0]))
    layers = {name:np.zeros(shape,np.uint8) for name in ('floor','obstacles','walls','closed_doors','rugs','original_thresholds')}
    source_ids = np.zeros(shape,np.int32)
    door_ids = np.zeros(shape,np.int32)
    room_ids = np.zeros(shape,np.int16)
    entities = sorted(scene['entities'],key=lambda e:len(e['path']),reverse=True)
    room_lookup = {r['path']:i+1 for i,r in enumerate(scene['rooms'])}
    mesh_records=[];skipped=collections.Counter();floor_heights=collections.Counter();threshold_edits=[]
    prims=list(Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()))
    # Extract floor first to obtain the physical support height by triangle area.
    ordered=sorted(prims,key=lambda p:0 if any(below(str(p.GetPath()),f) for f in floor_roots) else 1)
    floor_level=0.;zband=None
    for prim in ordered:
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path=str(prim.GetPath())
        is_floor=any(below(path,r) for r in floor_roots)
        is_rug=any(below(path,r) for r in rugs)
        door_index=next((i+1 for i,r in enumerate(leaf_roots) if below(path,r)),0)
        ancestors=[];cursor=prim
        while cursor and not cursor.IsPseudoRoot():
            ancestors.append(cursor);cursor=cursor.GetParent()
        if str(UsdGeom.Imageable(prim).ComputePurpose())=='guide' or any(p.GetAttribute('semantic:role').Get() in ('space','region','workspace') for p in ancestors):
            skipped['annotation_geometry']+=1;continue
        enabled=[p.GetAttribute('physics:collisionEnabled').Get() for p in ancestors]
        if prim.GetAttribute('physics:collisionEnabled').Get() is False and not is_floor and not is_rug and not door_index:
            skipped['explicit_noncollider']+=1;continue
        if not is_floor and zband is None:
            if not floor_heights:raise ValueError('No horizontal floor triangles')
            floor_level=max(floor_heights.items(),key=lambda item:item[1])[0]
            zband=[floor_level+.0001, floor_level+robot_bounds[1][2]-robot_bounds[0][2]+.05]
        b=bbox.ComputeWorldBound(prim).ComputeAlignedBox()
        if b.IsEmpty():skipped['empty_bound']+=1;continue
        native_bounds=np.asarray([b.GetMin(),b.GetMax()],float)*unit
        scaled_bounds=native_bounds.copy();scaled_bounds[:,:2]*=scale
        if not is_floor and not is_rug and not door_index and (native_bounds[1,2]<zband[0] or native_bounds[0,2]>zband[1]):
            skipped['outside_robot_height']+=1;continue
        if np.any(scaled_bounds[1,:2]<lo) or np.any(scaled_bounds[0,:2]>hi):
            skipped['outside_map']+=1;continue
        mesh=UsdGeom.Mesh(prim)
        points=np.asarray(mesh.GetPointsAttr().Get(),dtype=np.float64)
        if points.ndim!=2 or not len(points):continue
        matrix=np.asarray(cache.GetLocalToWorldTransform(prim))
        points=(points@matrix[:3,:3]+matrix[3,:3])*unit
        points[:,:2]*=scale
        counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),dtype=np.int64)
        indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=np.int64)
        if len(indices)!=counts.sum():raise ValueError('Invalid topology: '+path)
        holes=list(mesh.GetHoleIndicesAttr().Get() or [])
        architectural_door=any(below(path,r) for r in assemblies)
        if architectural_door and not door_index and not is_floor and not is_rug:
            offsets=np.r_[0,np.cumsum(counts)]
            highs=np.maximum.reduceat(points[indices,2],offsets[:-1])
            lows=np.minimum.reduceat(points[indices,2],offsets[:-1])
            # Fully flatten low stationary door tracks/sills for this explicit
            # open-door map scenario. Tall jambs, lintels and walls are untouched.
            low=(highs<=floor_level+.06)&(highs>floor_level+.005)&(lows>=floor_level-.005)
            low[np.asarray(holes,int)]=False
            if low.any():
                selected=np.flatnonzero(low)
                low_indices=np.concatenate([indices[offsets[i]:offsets[i+1]] for i in selected])
                low_faces=triangulate(points,counts[low],low_indices)
                raster_triangles(points[low_faces],layers['original_thresholds'],lo,resolution,1)
                floor_triangles=points[low_faces].copy();floor_triangles[:,:,2]=floor_level
                raster_triangles(floor_triangles,layers['floor'],lo,resolution,1)
                threshold_edits.append({'path':path,'removed_faces':selected.tolist(),
                    'removed_face_count':len(selected),'retained_face_count':int((~low).sum()),
                    'original_top_m':float(highs[low].max()),'floor_level_m':floor_level,
                    'policy_limit_m':.06,'_floor_triangles':floor_triangles,
                    'basis':'explicit flush open-door benchmark derivative; not original sill step-climbing validation'})
                holes+=selected.tolist()
        faces=triangulate(points,counts,indices,holes)
        triangles=points[faces]
        if not len(triangles):continue
        category=next((e['category'] for e in entities if below(path,e['path'])),'unclassified_geometry')
        record={'path':path,'category':category,'bounds_m':[points.min(0).tolist(),points.max(0).tolist()],
                'source_faces':len(counts),'triangles':len(triangles),'collision_enabled':enabled[0],
                'collision_approximation':prim.GetAttribute('physics:approximation').Get(),
                'geometry':'authored_mesh_triangles','layer':None}
        if is_floor:
            nz=np.ptp(triangles[:,:,2],axis=1)
            cross=np.cross(triangles[:,1,:2]-triangles[:,0,:2],triangles[:,2,:2]-triangles[:,0,:2])
            horizontal=(nz<1e-4)&(np.abs(cross)>1e-10)
            for z in np.unique(np.round(triangles[horizontal,0,2],3)):
                same=horizontal & (np.round(triangles[:,0,2],3)==z)
                floor_heights[float(z)]+=float(np.abs(cross[same]).sum()/2)
            # Actual floor projection only; this mask does not become an obstacle.
            record['layer']='floor'
            raster_triangles(triangles,layers['floor'],lo,resolution,1)
            owner=next((e.get('room_path') for e in entities if below(path,e['path']) and e.get('room_path')),None)
            if owner in room_lookup:raster_triangles(triangles,room_ids,lo,resolution,room_lookup[owner])
        elif is_rug:
            record['layer']='rugs';raster_triangles(triangles,layers['rugs'],lo,resolution,1)
        elif door_index:
            record['layer']='closed_doors';raster_triangles(triangles,layers['closed_doors'],lo,resolution,1)
            raster_triangles(triangles,door_ids,lo,resolution,door_index)
        else:
            keep=(triangles[:,:,2].max(1)>zband[0]+1e-7)&(triangles[:,:,2].min(1)<zband[1]-1e-7)
            # Room walls in the source contain horizontal floor finish faces
            # (0.1--1 mm above their floor). They are support, not vertical walls.
            # Preserve the strict envelope for all furniture and taller frames.
            architecture = architectural_door or category in ('wall','door_room') or any(below(path,r) for r in wall_roots)
            if architecture:
                skin=triangles[:,:,2].max(1)<=floor_level+.005
                record['ground_skin_triangles']=int(np.sum(keep & skin))
                keep &= ~skin
            triangles=triangles[keep]
            fully_inside=(triangles[:,:,2].min(1)>=zband[0])&(triangles[:,:,2].max(1)<=zband[1])
            clipped=clip_height_band(triangles[~fully_inside],zband[0],zband[1])
            record['height_clipped_source_triangles']=int(np.sum(~fully_inside))
            triangles=np.concatenate([triangles[fully_inside],clipped])
            record['projected_triangles']=len(triangles)
            record['layer']='obstacles'
            if len(triangles):
                raster_triangles(triangles,layers['obstacles'],lo,resolution,1)
                raster_triangles(triangles,source_ids,lo,resolution,len(mesh_records)+1)
                if any(below(path,r) for r in wall_roots) or category=='door_room' or architectural_door:
                    raster_triangles(triangles,layers['walls'],lo,resolution,1)
        mesh_records.append(record)
    # Save actual authored door state, so the geometry decision is inspectable.
    overlay=Usd.Stage.CreateNew(str(directory/'open_doors.usda'))
    overlay.GetRootLayer().subLayerPaths=[scene['usd_path']]
    overlay.SetDefaultPrim(overlay.GetPrimAtPath(scene['scene_prim_path']))
    UsdGeom.SetStageMetersPerUnit(overlay,unit);UsdGeom.SetStageUpAxis(overlay,'Z')
    author_flush_thresholds(overlay,stage,threshold_edits,scene['scene_prim_path'],unit,scale)
    # A joint below a deactivated leaf is already inactive. Authoring a child
    # after deactivating its ancestor would address a null composed prim.
    for path in minimal_roots(leaf_roots+joints):overlay.OverridePrim(path).SetActive(False)
    overlay.GetRootLayer().Save()
    occupancy=layers['obstacles'].astype(np.uint8)*254
    # No artificial obstacle at seams in the source floor meshes (Mission contract).
    np.save(directory/'costmap.npy',occupancy)
    np.savez_compressed(directory/'layers.npz',**layers,source_ids=source_ids,door_ids=door_ids,room_ids=room_ids)
    labels,n=ndimage.label((layers['floor']>0)&(occupancy==0))
    sizes=np.bincount(labels.ravel())[1:]*resolution**2
    dependencies=[{'path':layer.realPath,'sha256':digest(layer.realPath),'bytes':Path(layer.realPath).stat().st_size}
                  for layer in stage.GetUsedLayers() if layer.realPath]
    actual_hash=digest(scene['usd_path'])
    if actual_hash!=scene['usd_sha256']:raise ValueError('Scene source differs from catalog SHA256')
    for leaf in leaves:
        b=bbox.ComputeWorldBound(stage.GetPrimAtPath(leaf['path'])).ComputeAlignedBox()
        bb=np.asarray([b.GetMin(),b.GetMax()],float)*unit;bb[:,:2]*=scale
        leaf['bounds_m']=bb.tolist()
    report={'scene_id':scene['id'],'description':scene['description'],'source_usd':scene['usd_path'],
            'source_sha256':actual_hash,'dependencies':dependencies,'source_root':scene['scene_prim_path'],
            'meters_per_unit':unit,'up_axis':up,'source_root_transform':np.asarray(cache.GetLocalToWorldTransform(stage.GetDefaultPrim())).tolist(),
            'applied_world_scale_xyz':[scale,scale,1.0],'catalog_world_scale_not_reapplied':scene.get('world_scale'),
            'original_floor_bounds_m':raw_bounds,'resolution_m':resolution,'origin_xy_m':lo.tolist(),
            'width':shape[1],'height':shape[0],'floor_level_m':floor_level,'floor_height_area_m2':dict(floor_heights),
            'robot_height_envelope_m':zband,'robot_scale':1.,'occupancy_values':{'free':0,'occupied':254},
            'projection':'actual triangles clipped to G2 height before XY projection; conservative full-cell coverage; no mesh/room convex hull',
            'floor_policy':'actual floor saved separately; seams are not invented collision obstacles; architectural ground skins with top <=floor+5mm classified as floor',
            'door_policy':'fully open/retracted room-door leaves; low stationary door sills <=6cm replaced with flush floor in derived USD; tall frames, walls, cabinet/appliance fronts retained',
            'threshold_edits':threshold_edits,
            'door_leaves':leaves,'door_assemblies':assemblies,'ignored_carpet_roots':rugs,
            'rooms':scene['rooms'],'meshes':mesh_records,'skipped':dict(skipped),
            'floor_area_m2':float(layers['floor'].sum()*resolution**2),
            'free_floor_area_m2':float(np.sum((layers['floor']>0)&(occupancy==0))*resolution**2),
            'free_floor_components_over_1m2':sorted([float(v) for v in sizes if v>=1.],reverse=True),
            'seconds':time.monotonic()-started,'navigation_tests_run':False,
            'map_sha256':digest(directory/'costmap.npy')}
    (directory/'map.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return {k:report[k] for k in ('scene_id','width','height','seconds','floor_area_m2','free_floor_area_m2','free_floor_components_over_1m2')}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--catalog',type=Path,required=True)
    ap.add_argument('--robot',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=16);ap.add_argument('--resolution',type=float,default=.02)
    ap.add_argument('--scale',type=float,default=1.2);ap.add_argument('--scenes',nargs='*')
    a=ap.parse_args();os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:20])
    if not 1<=a.workers<=20:raise ValueError('CPU workers must be in [1,20]')
    a.output.mkdir(parents=True,exist_ok=False)
    source_hash=digest(__file__);catalog_hash=digest(a.catalog)
    catalog=json.loads(a.catalog.read_text());robot=json.loads(a.robot.read_text())
    scenes=[s for s in catalog['scenes'] if not a.scenes or s['id'] in a.scenes]
    # Compile kernels once before fork, not sixteen concurrent LLVM compilers.
    for dtype in (np.uint8,np.int32,np.int16):
        raster_triangles(np.zeros((0,3,3)),np.zeros((2,2),dtype),np.zeros(2),a.resolution,1)
    clip_height_band(np.zeros((0,3,3)),0.,1.)
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(scan,s,str(a.output),robot['bounds'],a.resolution,a.scale):s['id'] for s in scenes}
        for job in concurrent.futures.as_completed(jobs):
            try:result=job.result()
            except Exception as error:result={'scene_id':jobs[job],'error':repr(error),'traceback':traceback.format_exc()}
            results.append(result);print(json.dumps(result,ensure_ascii=False),flush=True)
            (a.output/'progress.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    assert digest(__file__)==source_hash and digest(a.catalog)==catalog_hash
    manifest={'catalog':str(a.catalog),'catalog_sha256':catalog_hash,'scanner':str(Path(__file__).resolve()),
              'scanner_sha256':source_hash,'robot_footprint':str(a.robot),'robot_sha256':digest(a.robot),
              'workers':a.workers,'cpu_affinity':sorted(os.sched_getaffinity(0)),
              'requested_scene_ids':[s['id'] for s in scenes],'results':results,
              'navigation_tests_run':False,'scale_xyz':[a.scale,a.scale,1.],'resolution_m':a.resolution}
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
