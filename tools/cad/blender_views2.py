import bpy, os, sys, math, glob, colorsys
from mathutils import Vector
argv = sys.argv[sys.argv.index("--")+1:]
mesh_dir, out_dir = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
sh = scene.display.shading
sh.light = "STUDIO"; sh.color_type = "OBJECT"; sh.show_object_outline = True; sh.show_cavity = True
scene.display.render_aa = "8"
scene.render.resolution_x = 1400; scene.render.resolution_y = 1050
scene.render.film_transparent = False
scene.world = bpy.data.worlds.new("W"); scene.world.color = (0.9, 0.9, 0.9)
objs = []
files = sorted(glob.glob(os.path.join(mesh_dir, "*.obj")))
for i, f in enumerate(files):
    bpy.ops.wm.obj_import(filepath=f, forward_axis="Y", up_axis="Z")
    new = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    name = os.path.splitext(os.path.basename(f))[0]
    h = (i * 0.618) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.55, 0.9)
    if "STS3215" in name: r, g, b = (0.15, 0.15, 0.15)
    if name == "jig": r, g, b = (0.92, 0.92, 0.88)
    for o in new:
        o.name = name; o.color = (r, g, b, 1.0); objs.append(o)
# overall bbox
mins = Vector((1e9,)*3); maxs = Vector((-1e9,)*3)
for o in objs:
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c)
        mins = Vector(map(min, mins, w)); maxs = Vector(map(max, maxs, w))
center = (mins + maxs) / 2; size = maxs - mins
print("bbox", tuple(mins), tuple(maxs))
# axes gizmo at origin: x red, y green, z blue, 60 mm long
def axis(name, dirv, col):
    bpy.ops.mesh.primitive_cylinder_add(radius=1.5, depth=60, location=tuple(Vector(dirv) * 30))
    o = bpy.context.object; o.name = name; o.color = (*col, 1)
    o.rotation_euler = Vector(dirv).to_track_quat("Z", "Y").to_euler()
    bpy.ops.mesh.primitive_cone_add(radius1=4, depth=10, location=tuple(Vector(dirv) * 65))
    c = bpy.context.object; c.color = (*col, 1); c.rotation_euler = o.rotation_euler
axis("X", (1,0,0), (1,0,0)); axis("Y", (0,1,0), (0,0.7,0)); axis("Z", (0,0,1), (0,0,1))
# light
bpy.ops.object.light_add(type="SUN", location=(0,0,500)); bpy.context.object.data.energy = 3
def render(name, direction, up, ortho_scale):
    from mathutils import Matrix
    cam_data = bpy.data.cameras.new(name); cam_data.type = "ORTHO"; cam_data.ortho_scale = ortho_scale
    cam_data.clip_end = 5000
    cam = bpy.data.objects.new(name, cam_data); scene.collection.objects.link(cam)
    d = Vector(direction).normalized()
    u = {"X": Vector((1,0,0)), "Y": Vector((0,1,0)), "Z": Vector((0,0,1))}[up]
    right = d.cross(u).normalized(); true_up = right.cross(d).normalized()
    rot = Matrix((right, true_up, -d)).transposed()  # columns = camera X, Y, Z in world
    cam.matrix_world = Matrix.Translation(center - d * 1000) @ rot.to_4x4()
    scene.camera = cam
    scene.render.filepath = os.path.join(out_dir, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("wrote", scene.render.filepath)
span = max(size) * 1.2
render("pose_side_from_plusX", (-1, 0, 0), "Y", span)
render("pose_front_from_plusZ", (0, 0, -1), "Y", span)
render("pose_top_from_plusY", (0, -1, 0), "Z", span)  # image-up = +Z (forward)
render("pose_iso", (-1, -0.7, -1), "Y", span)
render("pose_iso_rear", (1, -0.6, 1), "Y", span)
# detail views: wedge behind the gripper (from -X side) and rear cradle (from +X side)
center = Vector((0, 55, 105)); render("detail_wedge_from_minusX", (1, 0, 0), "Y", 130)
center = Vector((0, 50, -40)); render("detail_cradle_from_plusX", (-1, 0, 0), "Y", 130)
center = Vector((0, 60, -40)); render("detail_cradle_from_rear", (0, -0.3, 1), "Y", 130)
