import bpy, os, sys, math, glob, colorsys, json
from mathutils import Vector, Matrix
argv = sys.argv[sys.argv.index("--") + 1:]
mesh_dir, out_dir = argv[0], argv[1]
views = json.load(open(os.path.join(mesh_dir, "views.json")))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
sh = scene.display.shading
sh.light = "STUDIO"; sh.color_type = "OBJECT"; sh.show_object_outline = True; sh.show_cavity = True
scene.display.render_aa = "8"
scene.render.resolution_x = 1400; scene.render.resolution_y = 1050
scene.world = bpy.data.worlds.new("W"); scene.world.color = (0.9, 0.9, 0.9)
objs = []
for i, f in enumerate(sorted(glob.glob(os.path.join(mesh_dir, "*.obj")))):
    bpy.ops.wm.obj_import(filepath=f, forward_axis="Y", up_axis="Z")
    new = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    name = os.path.splitext(os.path.basename(f))[0]
    r, g, b = colorsys.hsv_to_rgb((i * 0.618) % 1.0, 0.55, 0.9)
    if "STS3215" in name: r, g, b = (0.15, 0.15, 0.15)
    if name == "jig_rear_base": r, g, b = (0.93, 0.93, 0.88)
    if name == "jig_rear_bracket": r, g, b = (0.90, 0.88, 0.76)
    if name == "jig_front_base": r, g, b = (0.80, 0.86, 0.95)
    if name == "jig_front_post": r, g, b = (0.72, 0.82, 0.95)
    if name == "jig_front_tower_lower": r, g, b = (0.64, 0.78, 0.95)
    if name == "jig_front_tower_upper": r, g, b = (0.56, 0.72, 0.95)
    if name == "jig_bar": r, g, b = (0.95, 0.82, 0.70)
    for o in new:
        o.name = name; o.color = (r, g, b, 1.0); objs.append(o)
mins = Vector((1e9,) * 3); maxs = Vector((-1e9,) * 3)
for o in objs:
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c)
        mins = Vector(map(min, mins, w)); maxs = Vector(map(max, maxs, w))
center = (mins + maxs) / 2; size = maxs - mins


def axis(name, dirv, col):
    bpy.ops.mesh.primitive_cylinder_add(radius=1.5, depth=60, location=tuple(Vector(dirv) * 30))
    o = bpy.context.object; o.name = name; o.color = (*col, 1)
    o.rotation_euler = Vector(dirv).to_track_quat("Z", "Y").to_euler()
    bpy.ops.mesh.primitive_cone_add(radius1=4, depth=10, location=tuple(Vector(dirv) * 65))
    c = bpy.context.object; c.color = (*col, 1); c.rotation_euler = o.rotation_euler


axis("X", (1, 0, 0), (1, 0, 0)); axis("Y", (0, 1, 0), (0, 0.7, 0)); axis("Z", (0, 0, 1), (0, 0, 1))
bpy.ops.object.light_add(type="SUN", location=(0, 0, 500)); bpy.context.object.data.energy = 3


def render(name, direction, up, ortho_scale):
    cam_data = bpy.data.cameras.new(name); cam_data.type = "ORTHO"; cam_data.ortho_scale = ortho_scale; cam_data.clip_end = 5000
    cam = bpy.data.objects.new(name, cam_data); scene.collection.objects.link(cam)
    d = Vector(direction).normalized()
    u = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}[up]
    right = d.cross(u).normalized(); true_up = right.cross(d).normalized()
    rot = Matrix((right, true_up, -d)).transposed()
    cam.matrix_world = Matrix.Translation(center - d * 1000) @ rot.to_4x4()
    scene.camera = cam
    scene.render.filepath = os.path.join(out_dir, name + ".png")
    bpy.ops.render.render(write_still=True)


span = max(size) * 1.15
render("jig_zero_side_from_plusX", (-1, 0, 0), "Y", span)
render("jig_zero_front_from_plusZ", (0, 0, -1), "Y", span)
render("jig_zero_top_from_plusY", (0, -1, 0), "Z", span)
render("jig_zero_iso", (-1, -0.7, -1), "Y", span)
render("jig_zero_iso_rear", (1, -0.6, 1), "Y", span)
center = Vector(views["collar"]); render("jig_zero_detail_collar_from_rear_above", (0.5, -0.9, 1), "Y", 190)
center = Vector(views["tower"]); render("jig_zero_detail_tower_from_front", (0, -0.35, -1), "Y", 120)
center = Vector(views["tower"]); render("jig_zero_detail_tower_from_plusX", (-1, -0.15, 0), "Y", 120)
center = Vector(views["post"]); render("jig_zero_detail_post_from_plusX", (-1, -0.2, 0), "Y", 130)
center = Vector(views["shoulder"]); render("jig_zero_detail_shoulder_from_minusX", (1, -0.15, 0), "Y", 150)
