import pyrealsense2 as rs
import numpy as np
import cv2
import customtkinter as ctk
from PIL import Image, ImageTk
import os
import re

# ---------- Depth Limits ----------
MIN_DIST = 0.1
MAX_DIST = 10.0

# ---------- RealSense Setup ----------
pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)

profile = pipeline.start(config)
align = rs.align(rs.stream.color)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()

# ---------- GUI ----------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

root = ctk.CTk()
root.geometry("1400x960")
root.title("RealSense Dataset Capture")

# ---------- Variables ----------
ffrrrr_var   = ctk.StringVar(value="000000")
height_var   = ctk.StringVar(value="0.8m")
lighting_var = ctk.StringVar(value="well")
sequence_var = ctk.StringVar(value="0001")
path1_var    = ctk.StringVar(value="dataset")
path2_var    = ctk.StringVar(value="session_01")

camera_mode       = False
distance_category = "unknown"
latest_color      = None
latest_depth      = None

ROOT_DIR = os.getcwd()

def get_next_sequence():
    save_path = get_save_path()
    color_dir = os.path.join(save_path, "color")

    if not os.path.exists(color_dir):
        return "0001"

    max_seq = 0

    for file in os.listdir(color_dir):
        if file.endswith(".jpg"):
            match = re.search(r'_(\d{4})\.jpg$', file)
            if match:
                num = int(match.group(1))
                if num > max_seq:
                    max_seq = num

    return str(max_seq + 1).zfill(4)

def get_save_path():
    return os.path.join(ROOT_DIR, path1_var.get().strip(), path2_var.get().strip())

def update_path_label():
    p = get_save_path()
    path_label.configure(text=f"{p}/\n  ├── color/\n  └── depth_raw/")

# ---------- Camera Frame ----------
camera_frame = ctk.CTkFrame(root)
camera_frame.pack(pady=10)

image_label = ctk.CTkLabel(camera_frame, text="")
image_label.pack()

# ---------- Controls ----------
controls = ctk.CTkFrame(root)
controls.pack(pady=8)

ctk.CTkLabel(controls, text="FFRRRR").grid(row=0, column=0, padx=5)
ffrrrr_entry = ctk.CTkEntry(controls, width=120, textvariable=ffrrrr_var)
ffrrrr_entry.grid(row=0, column=1, padx=5)

ctk.CTkLabel(controls, text="Height").grid(row=0, column=2, padx=5)
height_menu = ctk.CTkOptionMenu(controls, values=["0.8m", "1.2m", "1.6m"], variable=height_var)
height_menu.grid(row=0, column=3, padx=5)

ctk.CTkLabel(controls, text="Lighting").grid(row=0, column=4, padx=5)
lighting_menu = ctk.CTkOptionMenu(controls, values=["well", "dim"], variable=lighting_var)
lighting_menu.grid(row=0, column=5, padx=5)

ctk.CTkLabel(controls, text="Sequence").grid(row=0, column=6, padx=5)
sequence_entry = ctk.CTkEntry(controls, width=80, textvariable=sequence_var)
sequence_entry.grid(row=0, column=7, padx=5)

camera_toggle = ctk.CTkButton(controls, text="Camera Mode OFF")
camera_toggle.grid(row=0, column=8, padx=10)

# ---------- Path Input ----------
path_frame = ctk.CTkFrame(root)
path_frame.pack(pady=5, fill="x", padx=20)

ctk.CTkLabel(path_frame, text="Save Path", font=("Arial", 13, "bold")).grid(
    row=0, column=0, columnspan=6, sticky="w", padx=10, pady=(6, 2))

ctk.CTkLabel(path_frame, text=f"{ROOT_DIR}/").grid(row=1, column=0, padx=(10, 0), pady=4, sticky="e")

path1_entry = ctk.CTkEntry(path_frame, width=130, textvariable=path1_var)
path1_entry.grid(row=1, column=1, padx=4)

ctk.CTkLabel(path_frame, text="/").grid(row=1, column=2)

path2_entry = ctk.CTkEntry(path_frame, width=130, textvariable=path2_var)
path2_entry.grid(row=1, column=3, padx=4)

ctk.CTkLabel(path_frame, text="/ → color/  depth_raw/").grid(row=1, column=4, padx=(4, 10), sticky="w")

path_label = ctk.CTkLabel(path_frame, text="", font=("Courier", 11), anchor="w", justify="left")
path_label.grid(row=2, column=0, columnspan=6, padx=10, pady=(2, 6), sticky="w")

path1_var.trace_add("write", lambda *_: update_path_label())
path2_var.trace_add("write", lambda *_: update_path_label())
update_path_label()

# ---------- Status ----------
status_frame = ctk.CTkFrame(root)
status_frame.pack(pady=5)

distance_label = ctk.CTkLabel(status_frame, text="Distance: --", font=("Arial", 18))
distance_label.grid(row=0, column=0, padx=20)

status_label = ctk.CTkLabel(status_frame, text="Category: --", font=("Arial", 18))
status_label.grid(row=0, column=1, padx=20)

mode_label = ctk.CTkLabel(status_frame, text="Mode: Editing", font=("Arial", 18))
mode_label.grid(row=0, column=2, padx=20)

# ---------- Camera Mode Toggle ----------
def toggle_camera_mode():
    global camera_mode
    camera_mode = not camera_mode

    disabled_widgets = [
        ffrrrr_entry, sequence_entry, height_menu,
        lighting_menu, path1_entry, path2_entry
    ]

    if camera_mode:
        for w in disabled_widgets:
            w.configure(state="disabled")

        sequence_var.set(get_next_sequence())

        camera_toggle.configure(text="Camera Mode ON")
        mode_label.configure(text="Mode: Camera Capture")
        root.focus_set()
        
    else:
        for w in disabled_widgets:
            w.configure(state="normal")
        camera_toggle.configure(text="Camera Mode OFF")
        mode_label.configure(text="Mode: Editing")

camera_toggle.configure(command=toggle_camera_mode)

# ---------- Draw Crosshair ----------
def draw_crosshair(image, x, y):
    size = 15
    color = (0, 255, 0)
    cv2.line(image, (x - size, y), (x + size, y), color, 2)
    cv2.line(image, (x, y - size), (x, y + size), color, 2)

# ---------- Distance Tracker ----------
def track_distance(depth_meters):
    global distance_category
    h, w = depth_meters.shape
    cx, cy = w // 2, h // 2
    region = depth_meters[cy-5:cy+5, cx-5:cx+5]
    valid = region[region > 0]

    dist = np.median(valid) if len(valid) > 0 else MAX_DIST

    if dist <= 1.0:
        distance_category = "close"
    elif dist <= 1.6:
        distance_category = "medium"
    else:
        distance_category = "far"

    return dist, distance_category, cx, cy

# ---------- Lighting Detection ----------
def lightnessDetection(color_image):
    gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)

    # Adjusted thresholds
    DIM_THRESHOLD = 80
    WELL_THRESHOLD = 120

    # Get previous lighting state
    current = lighting_var.get()

    if brightness < DIM_THRESHOLD:
        lighting = "dim"
    elif brightness > WELL_THRESHOLD:
        lighting = "well"
    else:
        # stay in previous state to avoid flickering
        lighting = current

    return lighting, brightness

# ---------- Capture ----------
def capture_image(event=None):
    global latest_color, latest_depth

    if not camera_mode or latest_color is None:
        return

    save_path = get_save_path()
    color_dir = os.path.join(save_path, "color")
    depth_dir = os.path.join(save_path, "depth_raw")
    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    ffrrrr   = ffrrrr_var.get()
    height   = height_var.get()
    lighting = lighting_var.get()
    seq      = sequence_var.get()

    base_name  = f"{ffrrrr}_{height}_{distance_category}_{lighting}_{seq}"
    color_file = os.path.join(color_dir, f"{base_name}.jpg")
    depth_file = os.path.join(depth_dir, f"{base_name}_depth.png")

    cv2.imwrite(color_file, latest_color)
    cv2.imwrite(depth_file, latest_depth)

    print(f"Saved: {color_file}")
    print(f"Saved: {depth_file}")

    sequence_var.set(str(int(seq) + 1).zfill(4))

# ---------- Keyboard Shortcut ----------
def key_handler(event):
    if camera_mode and event.char.lower() == "p":
        capture_image()

root.bind("<Key>", key_handler)

# ---------- Frame Update ----------
def update_frame():
    global latest_color, latest_depth

    frames = pipeline.wait_for_frames()
    aligned = align.process(frames)

    color_frame = aligned.get_color_frame()
    depth_frame = aligned.get_depth_frame()

    if not color_frame or not depth_frame:
        root.after(10, update_frame)
        return

    color_image = np.asanyarray(color_frame.get_data())
    depth_image = np.asanyarray(depth_frame.get_data())

    # Lighting detection
    lighting, brightness = lightnessDetection(color_image)
    lighting_var.set(lighting)

    latest_color = color_image.copy()
    latest_depth = depth_image

    depth_meters = depth_image * depth_scale
    dist, status, cx, cy = track_distance(depth_meters)

    display = color_image.copy()
    draw_crosshair(display, cx, cy)

    cv2.putText(display, f"{dist:.2f}m", (cx + 10, cy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(display, f"Light: {lighting} ({brightness:.0f})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2)

    distance_label.configure(text=f"Distance: {dist:.2f} m")
    status_label.configure(text=f"Category: {status}")

    img_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img_rgb)
    imgtk = ImageTk.PhotoImage(img)
    image_label.imgtk = imgtk
    image_label.configure(image=imgtk)

    root.after(30, update_frame)

# ---------- Start ----------
update_frame()

try:
    root.mainloop()
finally:
    pipeline.stop()